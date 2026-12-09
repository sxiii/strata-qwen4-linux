# CMake generated Testfile for 
# Source directory: /home/sn/ai-models/qwen4-35b-a3b-amd-9700-xtx-recipe/Strata/engine/src/inkling2
# Build directory: /home/sn/ai-models/qwen4-35b-a3b-amd-9700-xtx-recipe/Strata/build-garuda/src/inkling2
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test("ink_host_sk_test" "/home/sn/ai-models/qwen4-35b-a3b-amd-9700-xtx-recipe/Strata/build-garuda/src/inkling2/ink_host_sk_test")
set_tests_properties("ink_host_sk_test" PROPERTIES  _CMAKE_TEST_BUILD_DEPENDS "/home/sn/ai-models/qwen4-35b-a3b-amd-9700-xtx-recipe/Strata/build-garuda/src/inkling2/ink_host_sk_test" _BACKTRACE_TRIPLES "/home/sn/ai-models/qwen4-35b-a3b-amd-9700-xtx-recipe/Strata/engine/src/inkling2/CMakeLists.txt;191;add_test;/home/sn/ai-models/qwen4-35b-a3b-amd-9700-xtx-recipe/Strata/engine/src/inkling2/CMakeLists.txt;0;")
add_test("strata_reader_layout_test" "/home/sn/ai-models/qwen4-35b-a3b-amd-9700-xtx-recipe/Strata/build-garuda/src/inkling2/strata_reader_layout_test")
set_tests_properties("strata_reader_layout_test" PROPERTIES  _CMAKE_TEST_BUILD_DEPENDS "/home/sn/ai-models/qwen4-35b-a3b-amd-9700-xtx-recipe/Strata/build-garuda/src/inkling2/strata_reader_layout_test" _BACKTRACE_TRIPLES "/home/sn/ai-models/qwen4-35b-a3b-amd-9700-xtx-recipe/Strata/engine/src/inkling2/CMakeLists.txt;264;add_test;/home/sn/ai-models/qwen4-35b-a3b-amd-9700-xtx-recipe/Strata/engine/src/inkling2/CMakeLists.txt;0;")
add_test("ink_vision_policy_test" "/home/sn/ai-models/qwen4-35b-a3b-amd-9700-xtx-recipe/Strata/build-garuda/src/inkling2/ink_vision_policy_test")
set_tests_properties("ink_vision_policy_test" PROPERTIES  _CMAKE_TEST_BUILD_DEPENDS "/home/sn/ai-models/qwen4-35b-a3b-amd-9700-xtx-recipe/Strata/build-garuda/src/inkling2/ink_vision_policy_test" _BACKTRACE_TRIPLES "/home/sn/ai-models/qwen4-35b-a3b-amd-9700-xtx-recipe/Strata/engine/src/inkling2/CMakeLists.txt;270;add_test;/home/sn/ai-models/qwen4-35b-a3b-amd-9700-xtx-recipe/Strata/engine/src/inkling2/CMakeLists.txt;0;")
add_test("ink_expert_split_test" "/home/sn/ai-models/qwen4-35b-a3b-amd-9700-xtx-recipe/Strata/build-garuda/src/inkling2/ink_expert_split_test")
set_tests_properties("ink_expert_split_test" PROPERTIES  _CMAKE_TEST_BUILD_DEPENDS "/home/sn/ai-models/qwen4-35b-a3b-amd-9700-xtx-recipe/Strata/build-garuda/src/inkling2/ink_expert_split_test" _BACKTRACE_TRIPLES "/home/sn/ai-models/qwen4-35b-a3b-amd-9700-xtx-recipe/Strata/engine/src/inkling2/CMakeLists.txt;277;add_test;/home/sn/ai-models/qwen4-35b-a3b-amd-9700-xtx-recipe/Strata/engine/src/inkling2/CMakeLists.txt;0;")
add_test("ink_tail_skip_test" "/home/sn/ai-models/qwen4-35b-a3b-amd-9700-xtx-recipe/Strata/build-garuda/src/inkling2/ink_tail_skip_test")
set_tests_properties("ink_tail_skip_test" PROPERTIES  _CMAKE_TEST_BUILD_DEPENDS "/home/sn/ai-models/qwen4-35b-a3b-amd-9700-xtx-recipe/Strata/build-garuda/src/inkling2/ink_tail_skip_test" _BACKTRACE_TRIPLES "/home/sn/ai-models/qwen4-35b-a3b-amd-9700-xtx-recipe/Strata/engine/src/inkling2/CMakeLists.txt;283;add_test;/home/sn/ai-models/qwen4-35b-a3b-amd-9700-xtx-recipe/Strata/engine/src/inkling2/CMakeLists.txt;0;")
add_test("ink_host_simd_test" "/home/sn/ai-models/qwen4-35b-a3b-amd-9700-xtx-recipe/Strata/build-garuda/src/inkling2/ink_host_simd_test")
set_tests_properties("ink_host_simd_test" PROPERTIES  _CMAKE_TEST_BUILD_DEPENDS "/home/sn/ai-models/qwen4-35b-a3b-amd-9700-xtx-recipe/Strata/build-garuda/src/inkling2/ink_host_simd_test" _BACKTRACE_TRIPLES "/home/sn/ai-models/qwen4-35b-a3b-amd-9700-xtx-recipe/Strata/engine/src/inkling2/CMakeLists.txt;289;add_test;/home/sn/ai-models/qwen4-35b-a3b-amd-9700-xtx-recipe/Strata/engine/src/inkling2/CMakeLists.txt;0;")
subdirs("hip")
