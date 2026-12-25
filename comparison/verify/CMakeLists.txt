cmake_minimum_required(VERSION 3.20)
project(posit_verify CXX)
if(NOT CMAKE_BUILD_TYPE)
	set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O2 -DNDEBUG")
set(CMAKE_CXX_STANDARD 20)
set(REFERENCE ${CMAKE_CURRENT_LIST_DIR}/../originals/universal CACHE PATH "the original library, see originals.sh")
set(CANDIDATE ${CMAKE_CURRENT_LIST_DIR}/../.. CACHE PATH "the copy of fastposit that is compared with it")
if(NOT EXISTS ${REFERENCE}/include/sw)
	message(FATAL_ERROR "Fetch the original first: comparison/originals.sh")
endif()
option(NATIVE "compile for this machine" ON)
if(NATIVE)
	add_compile_options(-march=native)
endif()
find_package(Threads REQUIRED)

# side.cpp once per library and group; upstream's namespace is renamed so nothing is merged at link time
function(verifier name definitions)   # name, extra definitions, then "group=nbits,es,nbits,es..." entries
	set(objects "")
	set(declarations "")
	set(reference_calls "")
	set(candidate_calls "")
	foreach(entry ${ARGN})
		string(REGEX REPLACE "=.*" "" group ${entry})
		string(REGEX REPLACE ".*=" "" configs ${entry})
		foreach(side reference candidate)
			set(object side_${side}_${group})
			if(NOT TARGET ${object})
				add_library(${object} OBJECT side.cpp)
				target_compile_definitions(${object} PRIVATE SIDE=${side} GROUP=${group} "CONFIGS=${configs}" ${definitions})
				if(side STREQUAL "reference")
					target_include_directories(${object} SYSTEM PRIVATE ${REFERENCE}/include/sw)
					target_compile_definitions(${object} PRIVATE sw=sw_ref)
				else()
					target_include_directories(${object} SYSTEM PRIVATE ${CANDIDATE}/include/sw)
				endif()
			endif()
			list(APPEND objects $<TARGET_OBJECTS:${object}>)
			string(APPEND declarations "void ${side}_group_${group}(Library&);\n")
			string(APPEND ${side}_calls " ${side}_group_${group}(l);")
		endforeach()
	endforeach()
	file(GENERATE OUTPUT ${CMAKE_BINARY_DIR}/${name}_libraries.cpp CONTENT
"#include \"side.hpp\"
${declarations}
const Library& reference() { static const Library lib = [] { Library l;${reference_calls} return l; }(); return lib; }
const Library& candidate() { static const Library lib = [] { Library l;${candidate_calls} return l; }(); return lib; }
")
	add_executable(${name} verify.cpp ${CMAKE_BINARY_DIR}/${name}_libraries.cpp ${objects})
	target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_LIST_DIR})
	target_link_libraries(${name} PRIVATE Threads::Threads)
endfunction()

# the six formats that matter here, and more: sizes that are not a power of two, the corners of
# the range the word arithmetic serves, and two sizes beyond it
verifier(verify "" p8=8,0,8,1,8,2 p16=16,1,16,2 p32=32,2)
verifier(verify_more "" a=3,0,4,1,5,0,5,2 b=6,3,8,3,9,1,10,2 c=12,1,16,0,16,3 d=16,5,20,1,24,2 e=31,1,32,0,32,1 f=32,3,32,5 g=40,2,64,2)
verifier(verify_math MATH_FUNCTIONS m8=8,0,8,2 m16=16,1 m17=16,2 m32=32,2 m10=5,1,10,1 m24=24,1,32,1)

# the vector code carries its own target attribute; native and unpacked compare with posit_word, not with upstream, and the
# others with single posits or the quire
foreach(name codec batch elementwise programs unpacked native)
  add_executable(${name} ${name}.cpp)
  target_include_directories(${name} PRIVATE ${CANDIDATE}/include/sw)
  target_link_libraries(${name} PRIVATE Threads::Threads)
  set_target_properties(${name} PROPERTIES COMPILE_OPTIONS "-Wall;-Wextra")
endforeach()
