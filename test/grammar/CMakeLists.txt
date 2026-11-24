# SPDX-License-Identifier: Apache-2.0

# ttiom_grammar's tests (003-SERVER/CONSTRAINED-DECODING/GRAMMAR). libttiom only for the tokenizer suite's
# Tokenizer and gguf::Reader.
add_executable(test_grammar
        check.hpp
        grammars.hpp
        test_ambiguity.cpp
        test_compile.cpp
        test_language.cpp
        test_mask.cpp
        test_threads.cpp
        test_time_bound.cpp
        test_tokenizer.cpp
        test_utf8.cpp
        test_vocabulary.cpp
        vocab.hpp
)

target_link_libraries(test_grammar
    PRIVATE
        ttiom_test_main
        ttiom_grammar
        libttiom
)

ttiom_add_test(NAME host_grammar COMMAND test_grammar --test-suite-exclude=tokenizer LABEL host)
set_tests_properties(host_grammar PROPERTIES RUN_SERIAL TRUE)  # alone under ctest -j: wall-clock bounds
# On the vocabulary of $TTIOM_ISTA_DIR's shard 1 (its header only, a few MB): the real trie and the mask costs.
ttiom_add_test(NAME host_grammar_tokenizer COMMAND test_grammar --test-suite=tokenizer
               LABEL host NEEDS TTIOM_ISTA_DIR)
