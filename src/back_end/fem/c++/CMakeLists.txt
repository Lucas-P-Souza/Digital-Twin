cmake_minimum_required(VERSION 3.14)
project(digital_twin_timeint LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Eigen3 QUIET)
find_package(pybind11 REQUIRED)

# If Eigen3 wasn't found on the system, fetch a pinned Eigen release via FetchContent.
# This keeps the module buildable out-of-the-box on systems without Eigen installed.
if(NOT Eigen3_FOUND)
	# Prefer a vendored Eigen copy in the repository if present (third_party/eigen-3.4.1)
	# CMakeLists is in src/back_end/fem/c++, so third_party is four levels up from here.
	set(THIRD_PARTY_EIGEN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/eigen-3.4.1")
	if(NOT DEFINED EIGEN3_INCLUDE_DIR AND EXISTS "${THIRD_PARTY_EIGEN_DIR}")
		message(STATUS "Using vendored Eigen include dir: ${THIRD_PARTY_EIGEN_DIR}")
		set(EIGEN3_INCLUDE_DIR ${THIRD_PARTY_EIGEN_DIR})
	endif()

	# Allow the user to provide a local Eigen include folder via -DEIGEN3_INCLUDE_DIR=...
	if(DEFINED EIGEN3_INCLUDE_DIR AND EXISTS "${EIGEN3_INCLUDE_DIR}")
		message(STATUS "Using user-provided Eigen include dir: ${EIGEN3_INCLUDE_DIR}")
		# Create an imported interface target for the local Eigen headers
	add_library(local_eigen INTERFACE)
	target_include_directories(local_eigen INTERFACE ${EIGEN3_INCLUDE_DIR})
	set(EIGEN_LIB_TARGET local_eigen)
	else()
		include(FetchContent)
		message(STATUS "Eigen3 not found - fetching Eigen 3.4.0 via FetchContent")
		FetchContent_Declare(
			eigen
			URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
		)
		FetchContent_MakeAvailable(eigen)

		# Create an imported interface target for the fetched Eigen
	add_library(local_eigen INTERFACE)
	target_include_directories(local_eigen INTERFACE ${eigen_SOURCE_DIR})
	set(EIGEN3_INCLUDE_DIR ${eigen_SOURCE_DIR})
	set(EIGEN_LIB_TARGET local_eigen)
	endif()
else()
	include_directories(${EIGEN3_INCLUDE_DIR})
	set(EIGEN_LIB_TARGET Eigen3::Eigen)
endif()

# Collect only the minimal C++ sources required by the Python bindings.
# We keep an explicit list instead of a broad GLOB to avoid compiling
# unrelated utilities (modal, interactions) that are not necessary for
# the time-integration bindings.
set(SRC_FEM_SRC
	${CMAKE_CURRENT_SOURCE_DIR}/src/fem/time_integration.cpp
	${CMAKE_CURRENT_SOURCE_DIR}/src/fem/formulation.cpp
)
# pybind bindings source is at project root (pybind_bindings.cpp)
set(SRC_FILES ${SRC_FEM_SRC} ${CMAKE_CURRENT_SOURCE_DIR}/pybind_bindings.cpp)

pybind11_add_module(dt_timeint ${SRC_FILES})
target_include_directories(dt_timeint PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(dt_timeint PRIVATE ${EIGEN_LIB_TARGET})
