// SPDX-License-Identifier: Apache-2.0

#include "json_schema_check.hpp"

#include <cmath>
#include <optional>
#include <set>
#include <string>
#include <string_view>

namespace ttiom::test::server {

namespace {

using nlohmann::json;
using Result = std::optional<std::string>;

Result fail(const std::string& at, const std::string& why) { return at + ": " + why; }

std::string escape(const std::string& key) {  // RFC 6901
    std::string r;
    for (const char c : key) {
        r += c == '~' ? std::string("~0") : c == '/' ? std::string("~1") : std::string(1, c);
    }
    return r;
}

const std::set<std::string_view> annotations = {"title", "description", "default", "examples", "$schema"};
const std::set<std::string_view> keywords = {
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "enum",
    "const",
    "anyOf",
    "oneOf",
    "$ref",
    "nullable",
    "$defs",
    "definitions"};

// Every keyword of every subschema is supported, whether a value reaches it or not.
Result check_keywords(const json& schema, const std::string& at) {
    if (schema.is_boolean()) {
        return std::nullopt;
    }
    if (!schema.is_object()) {
        return fail(at, "a schema is an object or a boolean");
    }
    for (const auto& [k, sub] : schema.items()) {
        const std::string here = at + "/" + escape(k);
        if (annotations.contains(k)) {
            continue;
        }
        if (!keywords.contains(k)) {
            return fail(here, "unsupported keyword " + k);
        }
        Result r;
        if (k == "properties" || k == "$defs" || k == "definitions") {
            if (!sub.is_object()) {
                return fail(here, k + " is not an object");
            }
            for (const auto& [name, s] : sub.items()) {
                r = check_keywords(s, here + "/" + escape(name));
                if (r) {
                    return r;
                }
            }
        } else if (k == "additionalProperties" || k == "items") {
            r = check_keywords(sub, here);
        } else if (k == "anyOf" || k == "oneOf") {
            if (!sub.is_array() || sub.empty()) {
                return fail(here, k + " is not a non-empty array");
            }
            for (std::size_t i = 0; i < sub.size() && !r; ++i) {
                r = check_keywords(sub[i], here + "/" + std::to_string(i));
            }
        }
        if (r) {
            return r;
        }
    }
    return std::nullopt;
}

bool has_type(const json& value, const std::string& t) {
    if (t == "integer") {
        return value.is_number_integer() ||
               (value.is_number_float() && std::trunc(value.get<double>()) == value.get<double>());
    }
    return (t == "null" && value.is_null()) || (t == "boolean" && value.is_boolean()) ||
           (t == "object" && value.is_object()) || (t == "array" && value.is_array()) ||
           (t == "number" && value.is_number()) || (t == "string" && value.is_string());
}

class Checker {
public:
    explicit Checker(const json& root) : root_(root) {}

    Result check(const json& schema, const json& value, const std::string& at, int refs = 0) {
        if (schema.is_boolean()) {
            return schema.get<bool>() ? std::nullopt : fail(at, "the schema is false");
        }
        if (schema.value("nullable", false) && value.is_null()) {
            return std::nullopt;
        }
        if (const auto t = schema.find("type"); t != schema.end()) {
            const json names = t->is_array() ? *t : json::array({*t});
            bool any = false;
            for (const json& n : names) {
                any = any || (n.is_string() && has_type(value, n.get<std::string>()));
            }
            if (!any) {
                return fail(at, "not of type " + t->dump());
            }
        }
        if (const auto e = schema.find("enum"); e != schema.end()) {
            bool any = false;
            for (const json& x : *e) {
                any = any || x == value;
            }
            if (!any) {
                return fail(at, "not in enum " + e->dump());
            }
        }
        if (const auto c = schema.find("const"); c != schema.end() && *c != value) {
            return fail(at, "not const " + c->dump());
        }
        for (const char* k : {"anyOf", "oneOf"}) {
            if (const auto alts = schema.find(k); alts != schema.end()) {
                bool any = false;
                for (const json& s : *alts) {
                    any = any || !check(s, value, at, refs);
                }
                if (!any) {
                    return fail(at, std::string("no branch of ") + k + " matches");
                }
            }
        }
        if (const auto r = schema.find("$ref"); r != schema.end()) {
            const std::string ref = r->is_string() ? r->get<std::string>() : "";
            if (!ref.starts_with("#/$defs/") && !ref.starts_with("#/definitions/")) {
                return fail(at, "unsupported $ref " + r->dump());
            }
            const json::json_pointer p(ref.substr(1));
            if (!root_.contains(p)) {
                return fail(at, "unresolved $ref " + ref);
            }
            if (refs > 64) {
                return fail(at, "$ref chain without progress at " + ref);
            }
            if (Result x = check(root_.at(p), value, at, refs + 1)) {
                return x;
            }
        }
        if (value.is_object()) {
            if (Result x = check_object(schema, value, at)) {
                return x;
            }
        }
        if (value.is_array()) {
            if (const auto items = schema.find("items"); items != schema.end()) {
                for (std::size_t i = 0; i < value.size(); ++i) {
                    if (Result x = check(*items, value[i], at + "/" + std::to_string(i))) {
                        return x;
                    }
                }
            }
        }
        return std::nullopt;
    }

private:
    Result check_object(const json& schema, const json& value, const std::string& at) {
        if (const auto req = schema.find("required"); req != schema.end()) {
            for (const json& n : *req) {
                if (!n.is_string() || !value.contains(n.get<std::string>())) {
                    return fail(at, "required property " + n.dump() + " missing");
                }
            }
        }
        const auto props = schema.find("properties");
        const auto add = schema.find("additionalProperties");
        for (const auto& [k, v] : value.items()) {
            const std::string here = at + "/" + escape(k);
            if (props != schema.end() && props->contains(k)) {
                if (Result x = check(props->at(k), v, here)) {
                    return x;
                }
            } else if (add != schema.end()) {
                if (Result x = check(*add, v, here)) {
                    return x;
                }
            }
        }
        return std::nullopt;
    }

    const json& root_;
};

}  // namespace

std::optional<std::string> schema_violation(const nlohmann::json& schema, const nlohmann::json& value) {
    if (Result r = check_keywords(schema, "#")) {
        return r;
    }
    return Checker(schema).check(schema, value, "");
}

}  // namespace ttiom::test::server
