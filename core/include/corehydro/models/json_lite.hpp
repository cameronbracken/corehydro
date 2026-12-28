// corehydro ADDITION -- no upstream C# counterpart.
//
// A minimal, self-contained JSON reader used by the shared fixture model-spec builder
// (models/model_spec.hpp). The three fixture harnesses each hold a `construct.model`
// object in their native form (nlohmann::json in the C++ test runner, a jsonlite list in
// R, a dict in Python); rather than re-implementing the model-construction logic three
// times -- or teaching the R/Python packages a third-party JSON dependency (the core must
// stay dependency-free for CRAN/PyPI) -- each harness re-serializes the spec to a JSON
// string and hands it to ONE shared C++ entry point, which parses it with this reader.
//
// Deliberately small: parse-only (no writer), values are immutable after parsing, numbers
// are always double (fixture specs carry no 64-bit integers), objects preserve insertion
// order in a flat key/value vector (specs are tiny -- no hashing needed). Standard JSON
// escapes including \uXXXX (BMP code points; surrogate pairs are rejected -- fixture specs
// are ASCII). Errors throw std::runtime_error with a byte offset.
//
// NOT a general-purpose JSON library: no comments, no trailing commas, no NaN/Infinity
// literals (fixture model specs encode plain finite numbers only; the runners' "inf"/"nan"
// STRING convention applies to assertion values, which never pass through this reader).
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace corehydro::models::spec {

class JsonValue {
   public:
    enum class Type { Null, Boolean, Number, String, Array, Object };

    Type type() const { return type_; }
    bool is_null() const { return type_ == Type::Null; }

    bool as_bool() const {
        require(Type::Boolean, "boolean");
        return boolean_;
    }
    double as_double() const {
        require(Type::Number, "number");
        return number_;
    }
    int as_int() const {
        const double d = as_double();
        if (!std::isfinite(d) ||
            d < static_cast<double>(std::numeric_limits<int>::min()) ||
            d > static_cast<double>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("model spec: integer value out of range");
        }
        return static_cast<int>(d);
    }
    const std::string& as_string() const {
        require(Type::String, "string");
        return string_;
    }
    const std::vector<JsonValue>& items() const {
        require(Type::Array, "array");
        return array_;
    }

    bool contains(const std::string& key) const {
        if (type_ != Type::Object) return false;
        for (const auto& kv : object_)
            if (kv.first == key) return true;
        return false;
    }
    const JsonValue& at(const std::string& key) const {
        require(Type::Object, "object");
        for (const auto& kv : object_)
            if (kv.first == key) return kv.second;
        throw std::runtime_error("model spec: missing required key '" + key + "'");
    }

    // Typed defaults for optional keys (explicit JSON null also falls back to default).
    std::string value_or(const std::string& key, const char* dflt) const {
        return contains(key) && !at(key).is_null() ? at(key).as_string() : std::string(dflt);
    }
    double value_or(const std::string& key, double dflt) const {
        return contains(key) && !at(key).is_null() ? at(key).as_double() : dflt;
    }
    int value_or(const std::string& key, int dflt) const {
        return contains(key) && !at(key).is_null() ? at(key).as_int() : dflt;
    }
    bool value_or(const std::string& key, bool dflt) const {
        return contains(key) && !at(key).is_null() ? at(key).as_bool() : dflt;
    }

    // Convenience: a JSON array of numbers -> std::vector<double>.
    std::vector<double> as_double_vector() const {
        std::vector<double> out;
        out.reserve(items().size());
        for (const JsonValue& v : items()) out.push_back(v.as_double());
        return out;
    }

    // The object's key/value pairs in insertion (= source) order. Needed by to_json_string
    // (below) and by fit_runner.hpp's fitted_spec, which re-emits an object's own entries plus
    // one extra key.
    const std::vector<std::pair<std::string, JsonValue>>& entries() const {
        require(Type::Object, "object");
        return object_;
    }

   private:
    friend class JsonParser;

    void require(Type expected, const char* name) const {
        if (type_ != expected)
            throw std::runtime_error(std::string("model spec: expected a JSON ") + name);
    }

    Type type_ = Type::Null;
    bool boolean_ = false;
    double number_ = 0.0;
    std::string string_;
    std::vector<JsonValue> array_;
    std::vector<std::pair<std::string, JsonValue>> object_;
};

class JsonParser {
   public:
    static JsonValue parse(const std::string& text) {
        JsonParser p(text);
        p.skip_ws();
        JsonValue v = p.parse_value();
        p.skip_ws();
        if (p.pos_ != p.s_.size()) p.fail("trailing characters after JSON value");
        return v;
    }

   private:
    explicit JsonParser(const std::string& text) : s_(text) {}

    [[noreturn]] void fail(const std::string& what) const {
        throw std::runtime_error("model spec JSON error at offset " + std::to_string(pos_) +
                                 ": " + what);
    }

    void skip_ws() {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r'))
            ++pos_;
    }

    char peek() const {
        if (pos_ >= s_.size())
            throw std::runtime_error("model spec JSON error: unexpected end of input");
        return s_[pos_];
    }

    void expect(char c) {
        if (peek() != c) fail(std::string("expected '") + c + "'");
        ++pos_;
    }

    bool consume_literal(const char* lit) {
        std::size_t n = 0;
        while (lit[n] != '\0') ++n;
        if (s_.compare(pos_, n, lit) != 0) return false;
        pos_ += n;
        return true;
    }

    JsonValue parse_value() {
        switch (peek()) {
            case '{':
                return parse_object();
            case '[':
                return parse_array();
            case '"':
                return parse_string_value();
            case 't':
            case 'f':
                return parse_boolean();
            case 'n':
                if (!consume_literal("null")) fail("invalid literal");
                return JsonValue{};  // Null
            default:
                return parse_number();
        }
    }

    static constexpr int kMaxDepth = 512;

    JsonValue parse_object() {
        if (++depth_ > kMaxDepth) fail("maximum JSON nesting depth exceeded");
        expect('{');
        JsonValue v;
        v.type_ = JsonValue::Type::Object;
        skip_ws();
        if (peek() == '}') {
            ++pos_;
            --depth_;
            return v;
        }
        while (true) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            expect(':');
            skip_ws();
            v.object_.emplace_back(std::move(key), parse_value());
            skip_ws();
            if (peek() == ',') {
                ++pos_;
                continue;
            }
            expect('}');
            --depth_;
            return v;
        }
    }

    JsonValue parse_array() {
        if (++depth_ > kMaxDepth) fail("maximum JSON nesting depth exceeded");
        expect('[');
        JsonValue v;
        v.type_ = JsonValue::Type::Array;
        skip_ws();
        if (peek() == ']') {
            ++pos_;
            --depth_;
            return v;
        }
        while (true) {
            skip_ws();
            v.array_.push_back(parse_value());
            skip_ws();
            if (peek() == ',') {
                ++pos_;
                continue;
            }
            expect(']');
            --depth_;
            return v;
        }
    }

    JsonValue parse_boolean() {
        JsonValue v;
        v.type_ = JsonValue::Type::Boolean;
        if (consume_literal("true")) {
            v.boolean_ = true;
        } else if (consume_literal("false")) {
            v.boolean_ = false;
        } else {
            fail("invalid literal");
        }
        return v;
    }

    JsonValue parse_number() {
        std::size_t start = pos_;
        // Enforce RFC 8259 JSON number syntax: -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size()) fail("invalid JSON value");
        if (s_[pos_] == '0') {
            ++pos_;
            if (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9')
                fail("invalid number with leading zero");
        } else if (s_[pos_] >= '1' && s_[pos_] <= '9') {
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        } else {
            fail("invalid JSON value");
        }
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9')
                fail("invalid number '" + s_.substr(start, pos_ - start) + "'");
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9')
                fail("invalid number '" + s_.substr(start, pos_ - start) + "'");
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        const std::string token = s_.substr(start, pos_ - start);
        // Parse under std::locale::classic() so comma-decimal LC_NUMERIC locales never break "1.5".
        // Cross-STL overflow vs. subnormal handling:
        //   - Overflow ("1e999"): libc++/MSVC set failbit + +-inf; libstdc++ sets failbit + +-DBL_MAX.
        //   - Exact DBL_MAX ("1.7976931348623157e308"): failbit is clear on every STL.
        //   - Subnormals / underflow ("4.94e-324", "1e-999"): libc++ sets failbit with |v| < DBL_MAX.
        // Because the RFC 8259 grammar was validated above, initializing to NaN and checking
        // non-finite or (failbit && |value| >= DBL_MAX) catches overflow portably without
        // rejecting valid subnormals or underflow-to-zero.
        std::istringstream iss(token);
        iss.imbue(std::locale::classic());
        double value = std::numeric_limits<double>::quiet_NaN();
        iss >> value;
        if (!std::isfinite(value) ||
            (iss.fail() && std::fabs(value) >= std::numeric_limits<double>::max())) {
            fail("number out of range '" + token + "'");
        }
        if (!iss.eof()) fail("invalid number '" + token + "'");
        JsonValue v;
        v.type_ = JsonValue::Type::Number;
        v.number_ = value;
        return v;
    }

    JsonValue parse_string_value() {
        JsonValue v;
        v.type_ = JsonValue::Type::String;
        v.string_ = parse_string();
        return v;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (true) {
            if (pos_ >= s_.size()) fail("unterminated string");
            char c = s_[pos_++];
            if (c == '"') return out;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (pos_ >= s_.size()) fail("unterminated escape");
            char e = s_[pos_++];
            switch (e) {
                case '"':
                case '\\':
                case '/':
                    out.push_back(e);
                    break;
                case 'b':
                    out.push_back('\b');
                    break;
                case 'f':
                    out.push_back('\f');
                    break;
                case 'n':
                    out.push_back('\n');
                    break;
                case 'r':
                    out.push_back('\r');
                    break;
                case 't':
                    out.push_back('\t');
                    break;
                case 'u':
                    append_unicode_escape(out);
                    break;
                default:
                    fail("invalid escape");
            }
        }
    }

    unsigned int read_hex4() {
        if (pos_ + 4 > s_.size()) fail("truncated \\u escape");
        unsigned int cp = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s_[pos_++];
            cp <<= 4;
            if (c >= '0' && c <= '9')
                cp |= static_cast<unsigned int>(c - '0');
            else if (c >= 'a' && c <= 'f')
                cp |= static_cast<unsigned int>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F')
                cp |= static_cast<unsigned int>(c - 'A' + 10);
            else
                fail("invalid \\u escape");
        }
        return cp;
    }

    void append_unicode_escape(std::string& out) {
        unsigned int cp = read_hex4();
        if (cp >= 0xD800 && cp <= 0xDBFF) {
            if (pos_ + 2 > s_.size() || s_[pos_] != '\\' || s_[pos_ + 1] != 'u')
                fail("unpaired high surrogate in \\u escape");
            pos_ += 2;
            unsigned int lo = read_hex4();
            if (lo < 0xDC00 || lo > 0xDFFF) fail("invalid low surrogate in \\u escape");
            cp = 0x10000U + (((cp - 0xD800U) << 10) | (lo - 0xDC00U));
        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
            fail("unpaired low surrogate in \\u escape");
        }
        // UTF-8 encode the Unicode scalar value.
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    const std::string& s_;
    std::size_t pos_ = 0;
    int depth_ = 0;
};

inline JsonValue parse_json(const std::string& text) { return JsonParser::parse(text); }

// --- Serialization (corehydro ADDITION; json_lite.hpp is otherwise parse-only) --------------
//
// A small writer, added for fit_runner.hpp's `fitted_spec`: the runner needs to hand a caller
// back the parsed `construct.model` object with the fitted values spliced in, and the only way
// to re-emit an already-parsed JsonValue is to serialize it ourselves (no third-party writer is
// available -- see the file header on staying dependency-free). Round-trips numbers via
// `%.17g`, matching the `spec_number` contract the R glue's `jsonlite::toJSON(digits = I(17))`
// already relies on for exact double round-tripping.
inline std::string escape_json_string(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out;
}

inline std::string format_json_number(double value) {
    if (!std::isfinite(value)) return "null";
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << std::setprecision(17) << value;
    return oss.str();
}

inline std::string to_json_string(const JsonValue& v) {
    switch (v.type()) {
        case JsonValue::Type::Null:
            return "null";
        case JsonValue::Type::Boolean:
            return v.as_bool() ? "true" : "false";
        case JsonValue::Type::Number:
            return format_json_number(v.as_double());
        case JsonValue::Type::String:
            return "\"" + escape_json_string(v.as_string()) + "\"";
        case JsonValue::Type::Array: {
            std::string out = "[";
            const auto& items = v.items();
            for (std::size_t i = 0; i < items.size(); ++i) {
                if (i != 0) out += ",";
                out += to_json_string(items[i]);
            }
            out += "]";
            return out;
        }
        case JsonValue::Type::Object: {
            std::string out = "{";
            const auto& entries = v.entries();
            for (std::size_t i = 0; i < entries.size(); ++i) {
                if (i != 0) out += ",";
                out += "\"" + escape_json_string(entries[i].first) + "\":" +
                       to_json_string(entries[i].second);
            }
            out += "}";
            return out;
        }
    }
    return "null";  // unreachable; silences -Wreturn-type on some compilers
}

}  // namespace corehydro::models::spec
