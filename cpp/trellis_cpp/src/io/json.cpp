#include "trellis/json.h"
#include <cctype>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace trellis {

const Json* Json::find(const std::string& key) const {
  if (!isObject()) return nullptr;
  for (auto& kv : asObject())
    if (kv.first == key) return &kv.second;
  return nullptr;
}
Json* Json::find(const std::string& key) {
  if (!isObject()) return nullptr;
  for (auto& kv : asObject())
    if (kv.first == key) return &kv.second;
  return nullptr;
}
void Json::set(const std::string& key, Json value) {
  if (!isObject()) v = Object{};
  for (auto& kv : asObject())
    if (kv.first == key) { kv.second = std::move(value); return; }
  asObject().emplace_back(key, std::move(value));
}
double Json::getNum(const std::string& key, double dflt) const {
  const Json* p = find(key);
  return (p && p->isNum()) ? p->asNum() : dflt;
}
int64_t Json::getInt(const std::string& key, int64_t dflt) const {
  const Json* p = find(key);
  return (p && p->isNum()) ? p->asInt() : dflt;
}
std::string Json::getString(const std::string& key, const std::string& dflt) const {
  const Json* p = find(key);
  return (p && p->isString()) ? p->asString() : dflt;
}
bool Json::getBool(const std::string& key, bool dflt) const {
  const Json* p = find(key);
  return (p && p->isBool()) ? p->asBool() : dflt;
}

namespace {
struct Parser {
  const std::string& s;
  size_t pos = 0;
  std::string* err;
  explicit Parser(const std::string& t, std::string* e) : s(t), err(e) {}
  bool fail(const std::string& m) { if (err) *err = m + " at offset " + std::to_string(pos); return false; }
  void ws() { while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) ++pos; }
  bool expect(char c) { ws(); if (pos < s.size() && s[pos] == c) { ++pos; return true; } return fail(std::string("expected '") + c + "'"); }
  bool parseValue(Json& out) {
    ws();
    if (pos >= s.size()) return fail("unexpected end of input");
    char c = s[pos];
    if (c == '{') return parseObject(out);
    if (c == '[') return parseArray(out);
    if (c == '"') { std::string str; if (!parseString(str)) return false; out = Json(std::move(str)); return true; }
    if (c == 't') { if (s.compare(pos, 4, "true") == 0) { pos += 4; out = Json(true); return true; } return fail("bad literal"); }
    if (c == 'f') { if (s.compare(pos, 5, "false") == 0) { pos += 5; out = Json(false); return true; } return fail("bad literal"); }
    if (c == 'n') { if (s.compare(pos, 4, "null") == 0) { pos += 4; out = Json(); return true; } return fail("bad literal"); }
    return parseNumber(out);
  }
  bool parseObject(Json& out) {
    ++pos; ws();
    Json::Object obj;
    if (pos < s.size() && s[pos] == '}') { ++pos; out = Json(std::move(obj)); return true; }
    while (true) {
      ws();
      std::string key;
      if (pos >= s.size() || s[pos] != '"' || !parseString(key)) return fail("expected object key");
      if (!expect(':')) return false;
      Json val;
      if (!parseValue(val)) return false;
      obj.emplace_back(std::move(key), std::move(val));
      ws();
      if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
      if (pos < s.size() && s[pos] == '}') { ++pos; break; }
      return fail("expected ',' or '}' in object");
    }
    out = Json(std::move(obj));
    return true;
  }
  bool parseArray(Json& out) {
    ++pos; ws();
    Json::Array arr;
    if (pos < s.size() && s[pos] == ']') { ++pos; out = Json(std::move(arr)); return true; }
    while (true) {
      Json val;
      if (!parseValue(val)) return false;
      arr.push_back(std::move(val));
      ws();
      if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
      if (pos < s.size() && s[pos] == ']') { ++pos; break; }
      return fail("expected ',' or ']' in array");
    }
    out = Json(std::move(arr));
    return true;
  }
  static void appendUtf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) out += (char)cp;
    else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) { out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F)); }
    else { out += (char)(0xF0 | (cp >> 18)); out += (char)(0x80 | ((cp >> 12) & 0x3F)); out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F)); }
  }
  bool parseHex4(uint32_t& cp) {
    if (pos + 4 > s.size()) return fail("bad \\u escape");
    cp = 0;
    for (int i = 0; i < 4; ++i) {
      char c = s[pos++];
      cp <<= 4;
      if (c >= '0' && c <= '9') cp |= (uint32_t)(c - '0');
      else if (c >= 'a' && c <= 'f') cp |= (uint32_t)(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') cp |= (uint32_t)(c - 'A' + 10);
      else return fail("bad hex digit");
    }
    return true;
  }
  bool parseString(std::string& out) {
    ++pos;  // opening quote
    out.clear();
    while (pos < s.size()) {
      char c = s[pos++];
      if (c == '"') return true;
      if (c == '\\') {
        if (pos >= s.size()) return fail("dangling escape");
        char e = s[pos++];
        switch (e) {
          case '"': out += '"'; break;
          case '\\': out += '\\'; break;
          case '/': out += '/'; break;
          case 'b': out += '\b'; break;
          case 'f': out += '\f'; break;
          case 'n': out += '\n'; break;
          case 'r': out += '\r'; break;
          case 't': out += '\t'; break;
          case 'u': {
            uint32_t cp;
            if (!parseHex4(cp)) return false;
            if (cp >= 0xD800 && cp <= 0xDBFF && pos + 1 < s.size() && s[pos] == '\\' && s[pos + 1] == 'u') {
              pos += 2; uint32_t lo;
              if (!parseHex4(lo)) return false;
              if (lo >= 0xDC00 && lo <= 0xDFFF) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            }
            appendUtf8(out, cp);
            break;
          }
          default: return fail("bad escape");
        }
      } else if ((unsigned char)c < 0x20) return fail("control char in string");
      else out += c;
    }
    return fail("unterminated string");
  }
  bool parseNumber(Json& out) {
    size_t start = pos;
    if (pos < s.size() && s[pos] == '-') ++pos;
    if (pos >= s.size()) return fail("bad number");
    if (s[pos] == '0') ++pos;
    else if (std::isdigit((unsigned char)s[pos])) { while (pos < s.size() && std::isdigit((unsigned char)s[pos])) ++pos; }
    else return fail("bad number");
    bool isFloat = false;
    if (pos < s.size() && s[pos] == '.') {
      isFloat = true; ++pos;
      if (pos >= s.size() || !std::isdigit((unsigned char)s[pos])) return fail("bad fraction");
      while (pos < s.size() && std::isdigit((unsigned char)s[pos])) ++pos;
    }
    if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
      isFloat = true; ++pos;
      if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
      if (pos >= s.size() || !std::isdigit((unsigned char)s[pos])) return fail("bad exponent");
      while (pos < s.size() && std::isdigit((unsigned char)s[pos])) ++pos;
    }
    std::string tok = s.substr(start, pos - start);
    try {
      if (!isFloat) {
        size_t used; long long v = std::stoll(tok, &used);
        if (used == tok.size()) { out = Json((int64_t)v); return true; }
      }
      out = Json(std::stod(tok));
      return true;
    } catch (...) { return fail("number out of range"); }
  }
};

void dumpString(const std::string& str, std::string& out) {
  out += '"';
  for (unsigned char c : str) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) { char buf[8]; std::snprintf(buf, sizeof(buf), "\\u%04x", c); out += buf; }
        else out += (char)c;
    }
  }
  out += '"';
}

void dumpInto(const Json& j, std::string& out, bool pretty, int indent) {
  if (j.isNull()) out += "null";
  else if (j.isBool()) out += j.asBool() ? "true" : "false";
  else if (j.isInt()) out += std::to_string(j.asInt());
  else if (j.isNum()) {
    double d = j.asNum();
    if (std::isfinite(d) && d == std::floor(d) && std::fabs(d) < 9.0e15) {
      char buf[32]; std::snprintf(buf, sizeof(buf), "%.1f", d); out += buf;
    } else {
      char buf[40]; std::snprintf(buf, sizeof(buf), "%.17g", d); out += buf;
    }
  } else if (j.isString()) dumpString(j.asString(), out);
  else if (j.isArray()) {
    out += '[';
    bool first = true;
    for (auto& e : j.asArray()) {
      if (!first) out += ',';
      first = false;
      if (pretty) { out += '\n'; out.append((size_t)(indent + 1) * 2, ' '); }
      dumpInto(e, out, pretty, indent + 1);
    }
    if (pretty && !j.asArray().empty()) { out += '\n'; out.append((size_t)indent * 2, ' '); }
    out += ']';
  } else if (j.isObject()) {
    out += '{';
    bool first = true;
    for (auto& kv : j.asObject()) {
      if (!first) out += ',';
      first = false;
      if (pretty) { out += '\n'; out.append((size_t)(indent + 1) * 2, ' '); }
      dumpString(kv.first, out);
      out += pretty ? ": " : ":";
      dumpInto(kv.second, out, pretty, indent + 1);
    }
    if (pretty && !j.asObject().empty()) { out += '\n'; out.append((size_t)indent * 2, ' '); }
    out += '}';
  }
}
}  // namespace

bool parseJson(const std::string& text, Json& out, std::string* error) {
  Parser p(text, error);
  if (!p.parseValue(out)) return false;
  p.ws();
  if (p.pos != text.size()) { if (error) *error = "trailing characters at offset " + std::to_string(p.pos); return false; }
  return true;
}

std::string dumpJson(const Json& j, bool pretty) {
  std::string out;
  dumpInto(j, out, pretty, 0);
  return out;
}

}  // namespace trellis
