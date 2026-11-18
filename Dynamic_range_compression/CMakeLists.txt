# CMakeList.txt: Dynamic_range_compression 的 CMake 项目，在此处包括源代码并定义
# 项目特定的逻辑。
#

add_subdirectory("cmodel640") 

# 将源代码添加到此项目的可执行文件。
add_executable (Dynamic_range_compression
"Dynamic_range_compression.cpp" 
"Dynamic_range_compression.h"
"quantitative_assessment.cpp"
"quantitative_assessment.h" 
"Quantization.h" 
"Quantization.cpp" 
"DDE_improvement.cpp" 
"DDE_improvement.h"
"guided_filter.cpp" 
"guided_filter.h"
"display.cpp" 
"display.h"
"cmodel640.h"
"cmodel640.cpp")

if (CMAKE_VERSION VERSION_GREATER 3.12)
  set_property(TARGET Dynamic_range_compression PROPERTY CXX_STANDARD 20)
endif()

# TODO: 如有需要，请添加测试并安装目标。
target_link_libraries(Dynamic_range_compression PRIVATE ${OpenCV_LIBS})
target_link_libraries(Dynamic_range_compression PRIVATE cmodel640)

target_compile_definitions(Dynamic_range_compression PRIVATE IMAGE_DIR="${CMAKE_SOURCE_DIR}/original_image")
target_compile_definitions(Dynamic_range_compression PRIVATE NOISE_IMAGE_DIR="${CMAKE_SOURCE_DIR}/noise_image")
