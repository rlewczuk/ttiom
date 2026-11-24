// SPDX-License-Identifier: Apache-2.0

#pragma once

// A test-only JSON Schema validator for the server's constrained-output subset (JSON Schema 2020-12 semantics):
// type (a name or an array; integer = an integral number), properties, required, additionalProperties (bool or
// schema), items, enum, const, anyOf, oneOf (checked as anyOf, as the server's converter treats it), local $ref
// into #/$defs/ and #/definitions/, nullable. The annotations title, description, default, examples and $schema
// are ignored; any other keyword is a violation, so a test schema cannot check less than it claims. Written apart
// from ttiom_chat's grammar builders: it is their oracle in the end-to-end tests.

#include <nlohmann/json.hpp>
#include <optional>
#include <string>

namespace ttiom::test::server {

// The first violation, as `<JSON pointer>: <reason>` (the value's pointer; a schema's for an unsupported
// keyword), or nullopt when value is valid.
std::optional<std::string> schema_violation(const nlohmann::json& schema, const nlohmann::json& value);

}  // namespace ttiom::test::server
