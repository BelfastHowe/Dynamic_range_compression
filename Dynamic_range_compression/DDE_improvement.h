#pragma once

#include "Dynamic_range_compression.h"
#include "quantitative_assessment.h"
#include "display.h"


int DDE_improvement();

int calc_Gradient_32F(cv::InputArray src, cv::OutputArray output);

double estimateNoiseWaveletMAD(cv::InputArray input);

