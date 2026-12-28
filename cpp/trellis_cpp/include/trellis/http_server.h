#pragma once
// Minimal HTTP/1.1 server (Winsock on Windows, sockets on POSIX) used by the
// C++ GUI: serves an HTML/JS client and runs the pipeline in-process.
// No Python, no third-party server library; browser is only a client.
#include <functional>
#include <map>
#include <string>

namespace trellis {

struct HttpRequest {
  std::string method, path, body;
  std::map<std::string, std::string> headers;  // lower-cased names
  std::string header(const std::string& name) const;  // case-insensitive
};

using HttpHandler = std::function<std::string(const HttpRequest&, std::string* contentType, int* status)>;

class HttpServer {
 public:
  HttpServer(const std::string& bind = "127.0.0.1", int port = 8765) : bind_(bind), port_(port) {}
  // Blocks serving until `shouldStop` returns true (checked per connection).
  bool serve(const HttpHandler& handler, const std::function<bool()>& shouldStop);
  int port() const { return port_; }

 private:
  std::string bind_;
  int port_;
};

}  // namespace trellis
