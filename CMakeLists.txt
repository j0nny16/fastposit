cmake_minimum_required(VERSION 3.22)
project(universal VERSION 5.1.0 LANGUAGES CXX)

# the library: headers only
add_library(universal INTERFACE)
add_library(universal::universal ALIAS universal)
target_compile_features(universal INTERFACE cxx_std_20)
target_include_directories(universal INTERFACE
	$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/sw>
	$<INSTALL_INTERFACE:include>)
if(MSVC)
	target_compile_options(universal INTERFACE /Zc:__cplusplus)
endif()

# As fast as possible by default, with the same results: programs that link the library from its source folder are built
# for the processor of this computer. OFF: for any processor of this kind. The array operations use AVX2 even then, if
# the program finds it when it runs. An installed library does not set this
option(UNIVERSAL_NATIVE "Build for the processor of this computer (-march=native)" ON)
if(UNIVERSAL_NATIVE AND NOT MSVC)
	include(CheckCXXCompilerFlag)
	check_cxx_compiler_flag(-march=native UNIVERSAL_HAS_MARCH_NATIVE)
	if(UNIVERSAL_HAS_MARCH_NATIVE)
		target_compile_options(universal INTERFACE $<BUILD_INTERFACE:-march=native>)
	endif()
endif()

include(GNUInstallDirs)
install(DIRECTORY include/sw/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(TARGETS universal EXPORT universal-targets)
install(EXPORT universal-targets FILE universal-config.cmake NAMESPACE universal:: DESTINATION share/universal)

option(UNIVERSAL_BUILD_TESTS "Build the regression tests" ${PROJECT_IS_TOP_LEVEL})
if(NOT UNIVERSAL_BUILD_TESTS)
	return()
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
	set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT MSVC)
	add_compile_options(-Wall -Wpedantic -Wno-narrowing -Wno-deprecated)
endif()
find_package(Threads)
link_libraries(universal)
if(Threads_FOUND)
	link_libraries(Threads::Threads)
endif()

# one program and one test for every source file
macro(compile_all testing prefix folder)
	foreach(source ${ARGN})
		get_filename_component(test ${source} NAME_WE)
		add_executable(${prefix}_${test} ${source})
		set_target_properties(${prefix}_${test} PROPERTIES FOLDER ${folder})
		if(${testing} STREQUAL "true")
			add_test(NAME ${prefix}_${test} COMMAND ${prefix}_${test})
		endif()
	endforeach()
endmacro()

enable_testing()
add_subdirectory(static/tapered/posit)
add_subdirectory(static/quire)
add_subdirectory(internal/blockbinary)
add_subdirectory(internal/blocksignificand)
