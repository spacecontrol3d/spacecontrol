#pragma once
// Minimal, dependency-free JSON parser/serializer (RFC 8259).
// Numbers are stored as int64 when integral, else double. Object key order
// is preserved (insertion order) so round-trips are stable.
#include <cstdint>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace trellis {

struct Json {
  using Array = std::vector<Json>;
  using Object = std::vector<std::pair<std::string, Json>>;

  std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array, Object> v;

  Json() : v(nullptr) {}
  Json(std::nullptr_t) : v(nullptr) {}
  Json(bool b) : v(b) {}
  Json(int i) : v((int64_t)i) {}
  Json(int64_t i) : v(i) {}
  Json(double d) : v(d) {}
  Json(const char* s) : v(std::string(s)) {}
  Json(std::string s) : v(std::move(s)) {}
  Json(Array a) : v(std::move(a)) {}
  Json(Object o) : v(std::move(o)) {}

  bool isNull() const { return std::holds_alternative<std::nullptr_t>(v); }
  bool isBool() const { return std::holds_alternative<bool>(v); }
  bool isInt() const { return std::holds_alternative<int64_t>(v); }
  bool isNum() const { return isInt() || std::holds_alternative<double>(v); }
  bool isString() const { return std::holds_alternative<std::string>(v); }
  bool isArray() const { return std::holds_alternative<Array>(v); }
  bool isObject() const { return std::holds_alternative<Object>(v); }

  bool asBool() const { return std::get<bool>(v); }
  int64_t asInt() const { return isInt() ? std::get<int64_t>(v) : (int64_t)std::get<double>(v); }
  double asNum() const { return isInt() ? (double)std::get<int64_t>(v) : std::get<double>(v); }
  const std::string& asString() const { return std::get<std::string>(v); }
  const Array& asArray() const { return std::get<Array>(v); }
  Array& asArray() { return std::get<Array>(v); }
  const Object& asObject() const { return std::get<Object>(v); }
  Object& asObject() { return std::get<Object>(v); }

  // Object helpers (return nullptr if absent / not an object).
  const Json* find(const std::string& key) const;
  Json* find(const std::string& key);
  void set(const std::string& key, Json value);
  double getNum(const std::string& key, double dflt) const;
  int64_t getInt(const std::string& key, int64_t dflt) const;
  std::string getString(const std::string& key, const std::string& dflt = "") const;
  bool getBool(const std::string& key, bool dflt) const;
};

bool parseJson(const std::string& text, Json& out, std::string* error = nullptr);
std::string dumpJson(const Json& j, bool pretty = false);

}  // namespace trellis
