#include "display.h"



// 选择适合坐标轴的刻度间隔，例如 1、2、5、10、20、50...
static int64_t chooseNiceStep(double raw)
{
    if (raw <= 1.0)
        return 1;

    const double power =
        std::pow(10.0, std::floor(std::log10(raw)));

    const double normalized = raw / power;

    double scale;
    if (normalized <= 1.0)
        scale = 1.0;
    else if (normalized <= 2.0)
        scale = 2.0;
    else if (normalized <= 5.0)
        scale = 5.0;
    else
        scale = 10.0;

    return std::max<int64_t>(
        1, static_cast<int64_t>(std::ceil(scale * power)));
}

// 将半整数索引转换为坐标标签：
// 0 -> "0", 1 -> "0.5", 2 -> "1", 3 -> "1.5" ...
static std::string formatHalfStep(int64_t index)
{
    std::ostringstream oss;

    if (index % 2 == 0)
    {
        oss << index / 2;
    }
    else
    {
        oss << std::fixed << std::setprecision(1)
            << static_cast<double>(index) * 0.5;
    }

    return oss.str();
}

// 显示以 0.5 为精确步长的直方图。
//
// xMin / xMax：显示的横轴数值范围。
//              传入负数表示自动使用数据范围。
// plotWidth / plotHeight：绘图区的默认宽度和高度。
//
// 注意：本函数要求输入为非负、有限且以 0.5 为步长的数值。
int showHalfStepHistogram(const std::vector<float>& values, const std::string& windowName, double xMin, double xMax, int plotWidth, int plotHeight)
{
    CV_Assert(!values.empty());
    CV_Assert(plotWidth > 0 && plotHeight > 0);

    // ========================================================
    // 1. 将所有数值精确映射到整数索引
    //
    // index = round(value * 2)
    //
    // 例如：
    // value = 0.0  -> index = 0
    // value = 0.5  -> index = 1
    // value = 1.0  -> index = 2
    // value = 1.5  -> index = 3
    // ========================================================

    std::vector<int> indices;
    indices.reserve(values.size());

    int minIndex = INT_MAX;
    int maxIndex = 0;

    for (float v : values)
    {
        CV_Assert(std::isfinite(v));
        CV_Assert(v >= 0.0f);

        const double scaled = static_cast<double>(v) * 2.0;
        const int64_t index = std::llround(scaled);

        // 检查输入是否确实以 0.5 为步长。
        CV_Assert(std::abs(scaled - static_cast<double>(index))
            < 1e-3);

        CV_Assert(index >= 0 && index < INT_MAX);

        indices.push_back(static_cast<int>(index));

        minIndex = std::min(minIndex, static_cast<int>(index));
        maxIndex = std::max(maxIndex, static_cast<int>(index));
    }

    std::cout << "hh_coefficients range: " << formatHalfStep(minIndex) << " ~ " << formatHalfStep(maxIndex) << std::endl;

    // ========================================================
    // 2. 统计每个精确取值出现的次数
    //
    // hist[k] 表示数值 k * 0.5 出现的次数。
    // 不合并相邻区间。
    // ========================================================

    std::vector<uint64_t> hist(
        static_cast<size_t>(maxIndex) + 1, 0);

    for (int index : indices)
    {
        ++hist[index];
    }

    // ========================================================
    // 3. 求中位数，用于图中标记
    // ========================================================

    std::vector<int> medianIndices = indices;

    const size_t mid = medianIndices.size() / 2;

    std::nth_element(
        medianIndices.begin(),
        medianIndices.begin() + mid,
        medianIndices.end());

    const int medianIndex = medianIndices[mid];

    // ========================================================
    // 4. 确定横轴显示范围
    //
    // 将横轴范围转换成 0.5 步长的整数索引。
    // ========================================================

    int64_t xStart;
    int64_t xEnd;

    if (xMin < 0.0)
        xStart = minIndex;
    else
        xStart = static_cast<int64_t>(
            std::ceil(xMin * 2.0 - 1e-9));

    if (xMax < 0.0)
        xEnd = maxIndex;
    else
        xEnd = static_cast<int64_t>(
            std::floor(xMax * 2.0 + 1e-9));

    CV_Assert(xStart >= 0);
    CV_Assert(xEnd >= xStart);

    // 只有一个柱时，稍微扩展坐标范围，避免图像退化。
    if (xStart == xEnd)
    {
        if (xStart > 0)
            --xStart;

        ++xEnd;
    }

    const int64_t numBins = xEnd - xStart + 1;

    // 防止误传极大的绘图范围造成内存或计算问题。
    CV_Assert(numBins <= 1000000);

    // 每个半步长取值至少分配一个横向像素，
    // 14-bit 数据的 HH 范围通常不超过 32767 个半步长索引。
    if (numBins <= 32767)
    {
        plotWidth = std::max(
            plotWidth, static_cast<int>(numBins));
    }
    else if (numBins > plotWidth)
    {
        std::cerr
            << "Warning: X range contains more bins than pixels. "
            << "Use xMin/xMax to zoom in for detailed inspection."
            << std::endl;
    }

    auto countAt = [&](int64_t index) -> uint64_t
        {
            if (index < 0 ||
                index >= static_cast<int64_t>(hist.size()))
            {
                return 0;
            }

            return hist[static_cast<size_t>(index)];
        };

    uint64_t maxCount = 0;

    for (int64_t i = xStart; i <= xEnd; ++i)
    {
        maxCount = std::max(maxCount, countAt(i));
    }

    // 避免空显示区间造成 Y 轴为零。
    if (maxCount == 0)
        maxCount = 1;

    const int64_t yStep =
        chooseNiceStep(std::ceil(maxCount / 5.0));

    const uint64_t yAxisMax =
        ((maxCount + yStep - 1) / yStep) * yStep;  //向上取整到 B 的倍数

    // ========================================================
   // 5. 创建绘图画布
   // ========================================================

    const int leftMargin = 110;
    const int rightMargin = 35;
    const int topMargin = 70;
    const int bottomMargin = 105;

    const int plotX0 = leftMargin;
    const int plotY0 = topMargin;
    const int plotX1 = plotX0 + plotWidth;
    const int plotY1 = plotY0 + plotHeight;

    cv::Mat canvas(
        topMargin + plotHeight + bottomMargin,
        leftMargin + plotWidth + rightMargin,
        CV_8UC3,
        cv::Scalar(255, 255, 255));

    const cv::Scalar axisColor(30, 30, 30);
    const cv::Scalar gridColor(225, 225, 225);
    const cv::Scalar barColor(210, 140, 70);  // BGR
    const cv::Scalar medianColor(40, 50, 220);

    const int font = cv::FONT_HERSHEY_SIMPLEX;

    // 标题
    std::ostringstream title;

    title << "HH |abs| Histogram"
        << "   N = " << values.size()
        << "   Bin step = 0.5"
        << "   Median = "
        << formatHalfStep(medianIndex);

    cv::putText(
        canvas,
        title.str(),
        cv::Point(plotX0, 35),
        font,
        0.65,
        axisColor,
        1,
        cv::LINE_AA);

    // ========================================================
    // 6. 绘制 Y 轴网格、刻度和标签
    // ========================================================

    for (uint64_t count = 0;
        count <= yAxisMax;)
    {
        const int y = plotY1 -
            cvRound(
                static_cast<double>(count) /
                static_cast<double>(yAxisMax) *
                plotHeight);

        cv::line(
            canvas,
            cv::Point(plotX0, y),
            cv::Point(plotX1, y),
            gridColor,
            1,
            cv::LINE_AA);

        const std::string label = std::to_string(count);

        int baseline = 0;
        const cv::Size textSize = cv::getTextSize(
            label, font, 0.45, 1, &baseline);

        cv::putText(
            canvas,
            label,
            cv::Point(
                plotX0 - 12 - textSize.width,
                y + textSize.height / 2),
            font,
            0.45,
            axisColor,
            1,
            cv::LINE_AA);

        if (yAxisMax - count < static_cast<uint64_t>(yStep))
            break;

        count += static_cast<uint64_t>(yStep);
    }

    // ========================================================
    // 7. 绘制 X 轴网格和刻度
    // ========================================================

    const int64_t xStep =
        chooseNiceStep(static_cast<double>(numBins) / 8.0);

    int64_t tick =
        ((xStart + xStep - 1) / xStep) * xStep;

    for (; tick <= xEnd;)
    {
        const int x = plotX0 + cvRound(
            (static_cast<double>(tick - xStart) + 0.5) /
            static_cast<double>(numBins) *
            plotWidth);

        cv::line(
            canvas,
            cv::Point(x, plotY0),
            cv::Point(x, plotY1),
            gridColor,
            1,
            cv::LINE_AA);

        const std::string label = formatHalfStep(tick);

        int baseline = 0;
        const cv::Size textSize = cv::getTextSize(
            label, font, 0.45, 1, &baseline);

        cv::putText(
            canvas,
            label,
            cv::Point(
                x - textSize.width / 2,
                plotY1 + 27),
            font,
            0.45,
            axisColor,
            1,
            cv::LINE_AA);

        if (xEnd - tick < xStep)
            break;

        tick += xStep;
    }

    // ========================================================
   // 8. 绘制直方图柱
   // ========================================================

    for (int64_t i = xStart; i <= xEnd; ++i)
    {
        const uint64_t count = countAt(i);

        if (count == 0)
            continue;

        const double binLeft =
            static_cast<double>(i - xStart) / numBins;

        const double binRight =
            static_cast<double>(i - xStart + 1) / numBins;

        const int x0 =
            plotX0 + static_cast<int>(
                std::floor(binLeft * plotWidth));

        int x1 =
            plotX0 + static_cast<int>(
                std::ceil(binRight * plotWidth)) - 1;

        x1 = std::max(x0, x1);

        const int yTop = plotY1 - cvRound(
            static_cast<double>(count) /
            static_cast<double>(yAxisMax) *
            plotHeight);

        cv::rectangle(
            canvas,
            cv::Point(x0, plotY1 - 1),
            cv::Point(x1, std::max(plotY0, yTop)),
            barColor,
            cv::FILLED);
    }

    // ========================================================
    // 9. 标记中位数位置
    // ========================================================

    if (medianIndex >= xStart && medianIndex <= xEnd)
    {
        const int medianX = plotX0 + cvRound(
            (static_cast<double>(medianIndex - xStart) + 0.5) /
            static_cast<double>(numBins) *
            plotWidth);

        // 红色虚线
        for (int y = plotY0; y < plotY1; y += 14)
        {
            cv::line(
                canvas,
                cv::Point(medianX, y),
                cv::Point(medianX, std::min(y + 7, plotY1)),
                medianColor,
                2,
                cv::LINE_AA);
        }

        cv::putText(
            canvas,
            "Median",
            cv::Point(medianX + 5, plotY0 + 20),
            font,
            0.45,
            medianColor,
            1,
            cv::LINE_AA);
    }

    // ========================================================
    // 10. 绘制坐标轴和轴名称
    // ========================================================

    cv::line(
        canvas,
        cv::Point(plotX0, plotY0),
        cv::Point(plotX0, plotY1),
        axisColor, 2);

    cv::line(
        canvas,
        cv::Point(plotX0, plotY1),
        cv::Point(plotX1, plotY1),
        axisColor, 2);

    // Y 轴标题使用竖排文字
    cv::Mat yLabelH(
        32, 100, CV_8UC3, cv::Scalar(255, 255, 255));

    cv::putText(
        yLabelH,
        "Count",
        cv::Point(3, 23),
        font,
        0.55,
        axisColor,
        1,
        cv::LINE_AA);

    cv::Mat yLabelV;
    cv::rotate(
        yLabelH,
        yLabelV,
        cv::ROTATE_90_COUNTERCLOCKWISE);

    const int yLabelX = 5;
    const int yLabelY =
        plotY0 + (plotHeight - yLabelV.rows) / 2;

    yLabelV.copyTo(
        canvas(cv::Rect(
            yLabelX, yLabelY,
            yLabelV.cols, yLabelV.rows)));

    // X 轴标题
    const std::string xLabel =
        "abs(HH) coefficient (step = 0.5)";

    int baseline = 0;
    const cv::Size xTextSize = cv::getTextSize(
        xLabel, font, 0.6, 1, &baseline);

    cv::putText(
        canvas,
        xLabel,
        cv::Point(
            plotX0 + (plotWidth - xTextSize.width) / 2,
            plotY1 + 75),
        font,
        0.6,
        axisColor,
        1,
        cv::LINE_AA);

    // 显示
    cv::namedWindow(windowName, cv::WINDOW_NORMAL);
    cv::imshow(windowName, canvas);

	imwrite_mdy_private(canvas, "HH_histogram.png");
    return 0;
}

// 选择适合坐标轴的刻度间隔，例如 1、2、5、10、20、50...
static int64_t chooseInfraredHistogramStep(double raw)
{
    if (raw <= 1.0)
        return 1;

    const double power =
        std::pow(10.0, std::floor(std::log10(raw)));

    const double normalized = raw / power;

    double scale;
    if (normalized <= 1.0)
        scale = 1.0;
    else if (normalized <= 2.0)
        scale = 2.0;
    else if (normalized <= 5.0)
        scale = 5.0;
    else
        scale = 10.0;

    return std::max<int64_t>(
        1, static_cast<int64_t>(std::ceil(scale * power)));
}

int showInfrared14BitHistogram(
    cv::InputArray input,
    const std::string& windowName,
    int xMin,
    int xMax,
    int plotWidth,
    int plotHeight,
    int binWidth)
{
    cv::Mat image = input.getMat();
    CV_Assert(!image.empty() && image.dims == 2);
    CV_Assert(image.type() == CV_16UC1);
    CV_Assert(plotWidth > 0 && plotHeight > 0);

    constexpr int grayLevels = 1 << 14;
    CV_Assert(binWidth >= 1 && binWidth <= grayLevels);

    // 1. 先逐灰度计数，保留计算原始中位数所需的精度。
    std::vector<uint64_t> hist(grayLevels, 0);
    int minGray = grayLevels - 1;
    int maxGray = 0;
    for (int y = 0; y < image.rows; ++y)
    {
        const auto* row = image.ptr<uint16_t>(y);
        for (int x = 0; x < image.cols; ++x)
        {
            const int gray = row[x];
            CV_Assert(gray < grayLevels);
            ++hist[gray];
            minGray = std::min(minGray, gray);
            maxGray = std::max(maxGray, gray);
        }
    }

    // 2. 用累计计数找全图中位数。像素数为偶数时取中间偏右的值。
    const uint64_t pixelCount = image.total();
    const uint64_t medianRank = pixelCount / 2;
    uint64_t cumulative = 0;
    int medianGray = minGray;
    for (; medianGray <= maxGray; ++medianGray)
    {
        cumulative += hist[medianGray];
        if (cumulative > medianRank)
            break;
    }

    // 3. 合并相邻灰度。若有余数，最后一箱包含剩余的灰度。
    const int totalBins = (grayLevels + binWidth - 1) / binWidth;
    std::vector<uint64_t> binCounts(totalBins, 0);
    for (int gray = minGray; gray <= maxGray; ++gray)
    {
        binCounts[gray / binWidth] += hist[gray];
    }

    const int firstGray = xMin < 0 ? minGray : xMin;
    const int lastGray = xMax < 0 ? maxGray : xMax;
    CV_Assert(firstGray <= lastGray && lastGray < grayLevels);
    const int firstBin = firstGray / binWidth;
    const int lastBin = lastGray / binWidth;
    const int numBins = lastBin - firstBin + 1;
    plotWidth = std::max(plotWidth, numBins);

    // 4. 纵轴按可见范围的最高柱缩放。
    const uint64_t maxCount = std::max<uint64_t>(1, *std::max_element(
        binCounts.begin() + firstBin, binCounts.begin() + lastBin + 1));
    const int64_t yStep =
        chooseInfraredHistogramStep(std::ceil(maxCount / 5.0));
    const uint64_t yAxisMax =
        ((maxCount + yStep - 1) / yStep) * yStep;

    // ========================================================
    // 5. 创建绘图画布
    // ========================================================

    const int leftMargin = 110;
    const int rightMargin = 35;
    const int topMargin = 70;
    const int bottomMargin = 105;

    const int plotX0 = leftMargin;
    const int plotY0 = topMargin;
    const int plotX1 = plotX0 + plotWidth;
    const int plotY1 = plotY0 + plotHeight;

    // 相邻箱的柱各占独立的像素列。
    const auto binEdgeX = [&](int64_t bin) {
        return plotX0 + static_cast<int>(
            (bin - firstBin) * plotWidth / numBins);
        };
    const auto binCenterX = [&](int64_t bin) {
        const int left = binEdgeX(bin);
        return left + (binEdgeX(bin + 1) - left - 1) / 2;
        };

    const int font = cv::FONT_HERSHEY_SIMPLEX;
    const std::string title = "14-bit Infrared Histogram";
    std::ostringstream stats;
    stats << "N = " << pixelCount
        << "   Min = " << minGray
        << "   Max = " << maxGray
        << "   Median = " << medianGray
        << "   Bin width = " << binWidth;

    const std::string statsText = stats.str();
    int titleBaseline = 0;
    const int headerWidth = std::max(
        cv::getTextSize(title, font, 0.65, 1, &titleBaseline).width,
        cv::getTextSize(statsText, font, 0.50, 1, &titleBaseline).width);

    cv::Mat canvas(
        topMargin + plotHeight + bottomMargin,
        leftMargin + std::max(plotWidth, headerWidth) + rightMargin,
        CV_8UC3,
        cv::Scalar(255, 255, 255));

    const cv::Scalar axisColor(30, 30, 30);
    const cv::Scalar gridColor(225, 225, 225);
    const cv::Scalar barColor(210, 140, 70);  // BGR
    const cv::Scalar medianColor(40, 50, 220);

    // 标题和全图统计信息。
    cv::putText(
        canvas, title, cv::Point(plotX0, 29),
        font, 0.65, axisColor, 1, cv::LINE_AA);
    cv::putText(
        canvas, statsText, cv::Point(plotX0, 53),
        font, 0.50, axisColor, 1, cv::LINE_AA);

    // ========================================================
    // 6. 绘制 Y 轴网格、刻度和标签
    // ========================================================

    for (uint64_t count = 0;
        count <= yAxisMax;)
    {
        const int y = plotY1 -
            cvRound(
                static_cast<double>(count) /
                static_cast<double>(yAxisMax) *
                plotHeight);

        cv::line(
            canvas,
            cv::Point(plotX0, y),
            cv::Point(plotX1, y),
            gridColor,
            1,
            cv::LINE_AA);

        const std::string label = std::to_string(count);

        int baseline = 0;
        const cv::Size textSize = cv::getTextSize(
            label, font, 0.45, 1, &baseline);

        cv::putText(
            canvas,
            label,
            cv::Point(
                plotX0 - 12 - textSize.width,
                y + textSize.height / 2),
            font,
            0.45,
            axisColor,
            1,
            cv::LINE_AA);

        if (yAxisMax - count < static_cast<uint64_t>(yStep))
            break;

        count += static_cast<uint64_t>(yStep);
    }

    // ========================================================
    // 7. 绘制 X 轴网格和刻度
    // ========================================================

    const int64_t xStep =
        chooseInfraredHistogramStep(static_cast<double>(numBins) / 8.0);

    const int64_t firstTick = ((firstBin + xStep - 1) / xStep) * xStep;

    for (int64_t tick = firstTick; tick <= lastBin; tick += xStep)
    {
        const int x = binCenterX(tick);

        cv::line(
            canvas,
            cv::Point(x, plotY0),
            cv::Point(x, plotY1),
            gridColor,
            1,
            cv::LINE_AA);

        const std::string label = std::to_string(tick * binWidth);

        int baseline = 0;
        const cv::Size textSize = cv::getTextSize(
            label, font, 0.45, 1, &baseline);

        cv::putText(
            canvas,
            label,
            cv::Point(
                x - textSize.width / 2,
                plotY1 + 27),
            font,
            0.45,
            axisColor,
            1,
            cv::LINE_AA);

    }

    // ========================================================
    // 8. 绘制直方图柱
    // ========================================================

    for (int bin = firstBin; bin <= lastBin; ++bin)
    {
        const uint64_t count = binCounts[bin];

        if (count == 0)
            continue;

        const int x0 = binEdgeX(bin);
        const int x1 = binEdgeX(bin + 1) - 1;
        const int yTop = plotY1 - cvRound(
            static_cast<double>(count) /
            static_cast<double>(yAxisMax) *
            plotHeight);

        cv::rectangle(
            canvas,
            cv::Point(x0, plotY1 - 1),
            cv::Point(x1, std::max(plotY0, yTop)),
            barColor,
            cv::FILLED);
    }

    // ========================================================
    // 9. 在中位数所属的柱中心画标记
    // ========================================================

    const int medianBin = medianGray / binWidth;
    if (medianBin >= firstBin && medianBin <= lastBin)
    {
        const int medianX = binCenterX(medianBin);

        // 红色虚线
        for (int y = plotY0; y < plotY1; y += 14)
        {
            cv::line(
                canvas,
                cv::Point(medianX, y),
                cv::Point(medianX, std::min(y + 7, plotY1)),
                medianColor,
                2,
                cv::LINE_AA);
        }

        cv::putText(
            canvas,
            "Median",
            cv::Point(medianX + 5, plotY0 + 20),
            font,
            0.45,
            medianColor,
            1,
            cv::LINE_AA);
    }

    // ========================================================
    // 10. 绘制坐标轴和轴名称
    // ========================================================

    cv::line(
        canvas,
        cv::Point(plotX0, plotY0),
        cv::Point(plotX0, plotY1),
        axisColor, 2);

    cv::line(
        canvas,
        cv::Point(plotX0, plotY1),
        cv::Point(plotX1, plotY1),
        axisColor, 2);

    // Y 轴标题使用竖排文字
    cv::Mat yLabelH(
        32, 100, CV_8UC3, cv::Scalar(255, 255, 255));

    cv::putText(
        yLabelH,
        "Count",
        cv::Point(3, 23),
        font,
        0.55,
        axisColor,
        1,
        cv::LINE_AA);

    cv::Mat yLabelV;
    cv::rotate(
        yLabelH,
        yLabelV,
        cv::ROTATE_90_COUNTERCLOCKWISE);

    const int yLabelX = 5;
    const int yLabelY =
        plotY0 + (plotHeight - yLabelV.rows) / 2;

    yLabelV.copyTo(
        canvas(cv::Rect(
            yLabelX, yLabelY,
            yLabelV.cols, yLabelV.rows)));

    // X 轴标题
    const std::string xLabel =
        binWidth == 1 ? "Gray level (DN)" : "Bin start (DN)";

    int baseline = 0;
    const cv::Size xTextSize = cv::getTextSize(
        xLabel, font, 0.6, 1, &baseline);

    cv::putText(
        canvas,
        xLabel,
        cv::Point(
            plotX0 + (plotWidth - xTextSize.width) / 2,
            plotY1 + 75),
        font,
        0.6,
        axisColor,
        1,
        cv::LINE_AA);

    // 显示
    cv::namedWindow(windowName, cv::WINDOW_NORMAL);
    cv::imshow(windowName, canvas);
    imwrite_mdy_private(canvas, "infrared_14bit_histogram.png");

    return 0;
}

