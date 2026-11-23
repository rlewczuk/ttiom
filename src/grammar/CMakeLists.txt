# SPDX-License-Identifier: Apache-2.0

# The constrained-decoding grammar engine (003-SERVER/CONSTRAINED-DECODING/GRAMMAR): host only, C++ standard
# library only, linking nothing.
add_library(ttiom_grammar STATIC
        compile.cpp
        impl.hpp
        matcher.cpp
        parse.cpp
        parse.hpp
        utf8.hpp
        vocabulary.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/grammar/grammar.hpp
)

target_include_directories(ttiom_grammar
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)
