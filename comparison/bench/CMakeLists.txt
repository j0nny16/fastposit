cmake_minimum_required(VERSION 3.20)
project(posit_bench CXX)

# Every benchmark is one source file built against each library, so only the library differs
if(NOT CMAKE_BUILD_TYPE)
	set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")
set(CMAKE_CXX_EXTENSIONS ON)

set(ORIGINALS ${CMAKE_CURRENT_LIST_DIR}/../originals CACHE PATH "what originals.sh fetched")
set(CANDIDATE ${CMAKE_CURRENT_LIST_DIR}/../.. CACHE PATH "the copy of fastposit that is measured")
if(NOT EXISTS ${ORIGINALS}/universal/include)
	message(FATAL_ERROR "Fetch the other libraries first: comparison/originals.sh")
endif()
set(OLD_INCLUDE      ${ORIGINALS}/universal-old/include)
set(UPSTREAM_INCLUDE ${ORIGINALS}/universal/include/sw)
set(FORK_INCLUDE     ${CANDIDATE}/include/sw)
find_package(Threads REQUIRED)

# posit_bench(name source...): name_old, name_upstream and name_fork
function(posit_bench name)
	foreach(lib old upstream fork)
		string(TOUPPER ${lib} LIB)
		set(target ${name}_${lib})
		add_executable(${target} ${ARGN})
		# SYSTEM: the warnings of the libraries do not matter here
		target_include_directories(${target} SYSTEM PRIVATE ${${LIB}_INCLUDE})
		target_compile_definitions(${target} PRIVATE POSIT_LIB_${LIB})
		# no fused multiply-add contraction in the float64 baseline
		target_compile_options(${target} PRIVATE -ffp-contract=off -Wall -Wextra)
		target_link_libraries(${target} PRIVATE Threads::Threads)
		if(lib STREQUAL "old")
			set_target_properties(${target} PROPERTIES CXX_STANDARD 17)
		else()
			set_target_properties(${target} PROPERTIES CXX_STANDARD 20)
		endif()
	endforeach()
endfunction()

posit_bench(lorenz    lorenz/main.cpp)
posit_bench(robertson robertson/main.cpp)
posit_bench(micro     micro/main.cpp)

# matrix products exist only in fastposit
add_executable(batch_fork batch/main.cpp)
target_include_directories(batch_fork SYSTEM PRIVATE ${FORK_INCLUDE})
target_compile_options(batch_fork PRIVATE -Wall -Wextra)
set_target_properties(batch_fork PROPERTIES CXX_STANDARD 20)
