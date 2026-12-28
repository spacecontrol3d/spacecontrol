#include "trellis/http_server.h"
#include <algorithm>
#include <cstring>
#include <cstdint>
#include <iostream>
#include <sstream>

#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace trellis {
namespace {
#if defined(_WIN32)
using SocketT = SOCKET;
const SocketT kInvalid = INVALID_SOCKET;
int closeSocket(SocketT s) { return closesocket(s); }
int lastError() { return WSAGetLastError(); }
#else
using SocketT = int;
const SocketT kInvalid = -1;
int closeSocket(SocketT s) { return ::close(s); }
int lastError() { return errno; }
#endif
bool sendAll(SocketT s, const std::string& data) {
  size_t sent = 0;
  while (sent < data.size()) {
    int n = ::send(s, data.data() + sent, (int)(data.size() - sent), 0);
    if (n <= 0) return false;
    sent += (size_t)n;
  }
  return true;
}
std::string toLower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char)std::tolower(c); });
  return s;
}
}  // namespace

std::string HttpRequest::header(const std::string& name) const {
  auto it = headers.find(toLower(name));
  return it == headers.end() ? std::string() : it->second;
}

bool HttpServer::serve(const HttpHandler& handler, const std::function<bool()>& shouldStop) {
#if defined(_WIN32)
  WSADATA wsa{};
  if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return false;
#endif
  SocketT listener = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listener == kInvalid) return false;
  int reuse = 1;
  ::setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, (const char*)&reuse, sizeof(reuse));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons((uint16_t)port_);
  if (bind_.empty() || bind_ == "0.0.0.0") addr.sin_addr.s_addr = htonl(INADDR_ANY);
  else addr.sin_addr.s_addr = inet_addr(bind_.c_str());
  if (::bind(listener, (sockaddr*)&addr, sizeof(addr)) != 0 || ::listen(listener, 8) != 0) {
    std::cerr << "HTTP listen failed on " << bind_ << ":" << port_ << " (error " << lastError() << ")\n";
    closeSocket(listener);
#if defined(_WIN32)
    WSACleanup();
#endif
    return false;
  }
  std::cout << "trellis-gui listening on http://" << bind_ << ":" << port_ << "\n";
  while (!shouldStop()) {
    SocketT client = ::accept(listener, nullptr, nullptr);
    if (client == kInvalid) {
      if (shouldStop()) break;
      continue;
    }
    // Read request (headers + Content-Length body).
    std::string raw;
    char buf[4096];
    int n = ::recv(client, buf, sizeof(buf), 0);
    if (n > 0) raw.append(buf, (size_t)n);
    std::string method, path;
    size_t lineEnd = raw.find("\r\n");
    if (lineEnd != std::string::npos) {
      std::string line = raw.substr(0, lineEnd);
      std::istringstream iss(line);
      iss >> method >> path;
    }
    size_t headerEnd = raw.find("\r\n\r\n");
    size_t contentLength = 0;
    if (headerEnd != std::string::npos) {
      std::string headers = raw.substr(0, headerEnd);
      std::string needle = "Content-Length:";
      size_t pos = toLower(headers).find(toLower(needle));
      if (pos != std::string::npos) contentLength = std::stoul(headers.substr(pos + needle.size()));
    }
    while (headerEnd != std::string::npos && raw.size() < headerEnd + 4 + contentLength) {
      int m = ::recv(client, buf, sizeof(buf), 0);
      if (m <= 0) break;
      raw.append(buf, (size_t)m);
    }
    HttpRequest req;
    req.method = method;
    req.path = path;
    if (headerEnd != std::string::npos) {
      std::istringstream hs(raw.substr(0, headerEnd));
      std::string hline;
      std::getline(hs, hline);  // request line
      while (std::getline(hs, hline)) {
        if (!hline.empty() && hline.back() == '\r') hline.pop_back();
        size_t colon = hline.find(':');
        if (colon != std::string::npos)
          req.headers[toLower(hline.substr(0, colon))] = hline.substr(colon + 1);
      }
    }
    if (headerEnd != std::string::npos && raw.size() > headerEnd + 4)
      req.body = raw.substr(headerEnd + 4, std::min(contentLength, raw.size() - headerEnd - 4));
    std::string contentType = "application/json";
    int status = 200;
    std::string responseBody;
    try {
      responseBody = handler(req, &contentType, &status);
    } catch (const std::exception& e) {
      status = 500;
      contentType = "application/json";
      responseBody = std::string("{\"error\": \"") + e.what() + "\"}";
    }
    std::string statusText = status == 200 ? "OK" : status == 404 ? "Not Found" : "Internal Server Error";
    std::string head = "HTTP/1.1 " + std::to_string(status) + " " + statusText + "\r\n"
                       "Content-Type: " + contentType + "\r\n"
                       "Content-Length: " + std::to_string(responseBody.size()) + "\r\n"
                       "Connection: close\r\n\r\n";
    sendAll(client, head);
    sendAll(client, responseBody);
    closeSocket(client);
  }
  closeSocket(listener);
#if defined(_WIN32)
  WSACleanup();
#endif
  return true;
}

}  // namespace trellis
