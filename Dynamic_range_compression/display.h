#pragma once
#include "Dynamic_range_compression.h"


int showHalfStepHistogram(
    const std::vector<float>& values,
    const std::string& windowName = "HH Coefficient Histogram",
    double xMin = -1.0,
    double xMax = -1.0,
    int plotWidth = 1400,
    int plotHeight = 600);


// 输入像素必须是存放在 CV_16UC1 中的原始 14 位灰度。
// binWidth 指定每根柱包含的灰度级数，分箱从灰度 0 开始。
// 显示与 [xMin, xMax] 相交的完整箱，任一侧传负数则使用数据范围。
int showInfrared14BitHistogram(
    cv::InputArray input,
    const std::string& windowName = "14-bit IR Histogram",
    int xMin = -1,
    int xMax = -1,
    int plotWidth = 1400,
    int plotHeight = 600,
    int binWidth = 1);
