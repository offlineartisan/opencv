/*M///////////////////////////////////////////////////////////////////////////////////////
//
//  IMPORTANT: READ BEFORE DOWNLOADING, COPYING, INSTALLING OR USING.
//
//  By downloading, copying, installing or using the software you agree to this license.
//  If you do not agree to this license, do not download, install,
//  copy or use the software.
//
//
//                        Intel License Agreement
//                For Open Source Computer Vision Library
//
// Copyright (C) 2000, Intel Corporation, all rights reserved.
// Third party copyrights are property of their respective owners.
//
// Redistribution and use in source and binary forms, with or without modification,
// are permitted provided that the following conditions are met:
//
//   * Redistribution's of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
//
//   * Redistribution's in binary form must reproduce the above copyright notice,
//     this list of conditions and the following disclaimer in the documentation
//     and/or other materials provided with the distribution.
//
//   * The name of Intel Corporation may not be used to endorse or promote products
//     derived from this software without specific prior written permission.
//
// This software is provided by the copyright holders and contributors "as is" and
// any express or implied warranties, including, but not limited to, the implied
// warranties of merchantability and fitness for a particular purpose are disclaimed.
// In no event shall the Intel Corporation or contributors be liable for any direct,
// indirect, incidental, special, exemplary, or consequential damages
// (including, but not limited to, procurement of substitute goods or services;
// loss of use, data, or profits; or business interruption) however caused
// and on any theory of liability, whether in contract, strict liability,
// or tort (including negligence or otherwise) arising in any way out of
// the use of this software, even if advised of the possibility of such damage.
//
//M*/

#include "test_precomp.hpp"
#include <cstring>
#include <limits>

namespace opencv_test { namespace {

BIGDATA_TEST(Imgproc_Threshold, huge)
{
    Mat m(65000, 40000, CV_8U);
    ASSERT_FALSE(m.isContinuous());

    uint64 i, n = (uint64)m.rows*m.cols;
    for( i = 0; i < n; i++ )
        m.data[i] = (uchar)(i & 255);

    cv::threshold(m, m, 127, 255, cv::THRESH_BINARY);
    int nz = cv::countNonZero(m);  // FIXIT 'int' is not enough here (overflow is possible with other inputs)
    ASSERT_EQ((uint64)nz, n / 2);
}

TEST(Imgproc_Threshold, threshold_dryrun)
{
    Size sz(16, 16);
    Mat input_original(sz, CV_8U, Scalar::all(2));
    Mat input = input_original.clone();
    std::vector<int> threshTypes = {THRESH_BINARY, THRESH_BINARY_INV, THRESH_TRUNC, THRESH_TOZERO, THRESH_TOZERO_INV};
    std::vector<int> threshFlags = {0, THRESH_OTSU, THRESH_TRIANGLE};
    for(int threshType : threshTypes)
    {
        for(int threshFlag : threshFlags)
        {
            const int _threshType = threshType | threshFlag | THRESH_DRYRUN;
            cv::threshold(input, input, 2.0, 0.0, _threshType);
            EXPECT_MAT_NEAR(input, input_original, 0);
        }
    }
}

typedef tuple < bool, int, int, int, int > Imgproc_Threshold_Masked_Params_t;

typedef testing::TestWithParam< Imgproc_Threshold_Masked_Params_t > Imgproc_Threshold_Masked_Fixed;

TEST_P(Imgproc_Threshold_Masked_Fixed, threshold_mask_fixed)
{
    bool useROI = get<0>(GetParam());
    int depth = get<1>(GetParam());
    int cn = get<2>(GetParam());
    int threshType = get<3>(GetParam());
    int threshFlag = get<4>(GetParam());

    const int _threshType = threshType | threshFlag;
    Size sz(127, 127);
    Size wrapperSize = useROI ? Size(sz.width+4, sz.height+4) : sz;
    Mat wrapper(wrapperSize, CV_MAKETYPE(depth, cn));
    Mat input = useROI ? Mat(wrapper, Rect(Point(), sz)) : wrapper;
    cv::randu(input, cv::Scalar::all(0), cv::Scalar::all(255));

    Mat mask = cv::Mat::zeros(sz, CV_8UC1);
    cv::RotatedRect ellipseRect((cv::Point2f)cv::Point(sz.width/2, sz.height/2), (cv::Size2f)sz, 0);
    cv::ellipse(mask, ellipseRect, cv::Scalar::all(255), cv::FILLED);//for very different mask alignments

    Mat output_with_mask = cv::Mat::zeros(sz, input.type());
    cv::thresholdWithMask(input, output_with_mask, mask, 127, 255, _threshType);

    cv::bitwise_not(mask, mask);
    input.copyTo(output_with_mask, mask);

    Mat output_without_mask;
    cv::threshold(input, output_without_mask, 127, 255, _threshType);
    input.copyTo(output_without_mask, mask);

    EXPECT_MAT_NEAR(output_with_mask, output_without_mask, 0);
}

INSTANTIATE_TEST_CASE_P(/*nothing*/, Imgproc_Threshold_Masked_Fixed,
    testing::Combine(
        testing::Values(false, true),//use roi
        testing::Values(CV_8U, CV_16U, CV_16S, CV_32F, CV_64F),//depth
        testing::Values(1, 3),//channels
        testing::Values(THRESH_BINARY, THRESH_BINARY_INV, THRESH_TRUNC, THRESH_TOZERO, THRESH_TOZERO_INV),// threshTypes
        testing::Values(0)
    )
);

typedef testing::TestWithParam< Imgproc_Threshold_Masked_Params_t > Imgproc_Threshold_Masked_Auto;

TEST_P(Imgproc_Threshold_Masked_Auto, threshold_mask_auto)
{
    bool useROI = get<0>(GetParam());
    int depth = get<1>(GetParam());
    int cn = get<2>(GetParam());
    int threshType = get<3>(GetParam());
    int threshFlag = get<4>(GetParam());

    if (threshFlag == THRESH_TRIANGLE && depth != CV_8U)
        throw SkipTestException("THRESH_TRIANGLE option supports CV_8UC1 input only");

    const int _threshType = threshType | threshFlag;
    Size sz(127, 127);
    Size wrapperSize = useROI ? Size(sz.width+4, sz.height+4) : sz;
    Mat wrapper(wrapperSize, CV_MAKETYPE(depth, cn));
    Mat input = useROI ? Mat(wrapper, Rect(Point(), sz)) : wrapper;
    cv::randu(input, cv::Scalar::all(0), cv::Scalar::all(255));

    //for OTSU and TRIANGLE, we use a rectangular mask that can be just cropped
    //in order to compute the threshold of the non-masked version
    Mat mask = cv::Mat::zeros(sz, CV_8UC1);
    cv::Rect roiRect(sz.width/4, sz.height/4, sz.width/2, sz.height/2);
    cv::rectangle(mask, roiRect, cv::Scalar::all(255), cv::FILLED);

    Mat output_with_mask = cv::Mat::zeros(sz, input.type());
    const double autoThreshWithMask = cv::thresholdWithMask(input, output_with_mask, mask, 127, 255, _threshType);
    output_with_mask = Mat(output_with_mask, roiRect);

    Mat output_without_mask;
    const double autoThresholdWithoutMask = cv::threshold(Mat(input, roiRect), output_without_mask, 127, 255, _threshType);

    ASSERT_EQ(autoThreshWithMask, autoThresholdWithoutMask);
    EXPECT_MAT_NEAR(output_with_mask, output_without_mask, 0);
}

INSTANTIATE_TEST_CASE_P(/*nothing*/, Imgproc_Threshold_Masked_Auto,
    testing::Combine(
        testing::Values(false, true),//use roi
        testing::Values(CV_8U, CV_16U),//depth
        testing::Values(1),//channels
        testing::Values(THRESH_BINARY, THRESH_BINARY_INV, THRESH_TRUNC, THRESH_TOZERO, THRESH_TOZERO_INV),// threshTypes
        testing::Values(THRESH_OTSU, THRESH_TRIANGLE)
    )
);

TEST(Imgproc_Threshold, regression_THRESH_TOZERO_IPP_16085)
{
    Size sz(16, 16);
    Mat input(sz, CV_32F, Scalar::all(2));
    Mat result;
    cv::threshold(input, result, 2.0, 0.0, THRESH_TOZERO);
    EXPECT_EQ(0, cv::norm(result, NORM_INF));
}

TEST(Imgproc_Threshold, regression_THRESH_TOZERO_IPP_21258)
{
    Size sz(16, 16);
    float val = nextafterf(16.0f, 0.0f);  // 0x417fffff, all bits in mantissa are 1
    Mat input(sz, CV_32F, Scalar::all(val));
    Mat result;
    cv::threshold(input, result, val, 0.0, THRESH_TOZERO);
    EXPECT_EQ(0, cv::norm(result, NORM_INF));
}

TEST(Imgproc_Threshold, regression_THRESH_TOZERO_IPP_21258_Min)
{
    Size sz(16, 16);
    float min_val = -std::numeric_limits<float>::max();
    Mat input(sz, CV_32F, Scalar::all(min_val));
    Mat result;
    cv::threshold(input, result, min_val, 0.0, THRESH_TOZERO);
    EXPECT_EQ(0, cv::norm(result, NORM_INF));
}

TEST(Imgproc_Threshold, regression_THRESH_TOZERO_IPP_21258_Max)
{
    Size sz(16, 16);
    float max_val = std::numeric_limits<float>::max();
    Mat input(sz, CV_32F, Scalar::all(max_val));
    Mat result;
    cv::threshold(input, result, max_val, 0.0, THRESH_TOZERO);
    EXPECT_EQ(0, cv::norm(result, NORM_INF));
}

TEST(Imgproc_AdaptiveThreshold, mean)
{
    const string input_path = cvtest::findDataFile("../cv/shared/baboon.png");
    Mat input = imread(input_path, IMREAD_GRAYSCALE);
    Mat result;

    cv::adaptiveThreshold(input, result, 255, ADAPTIVE_THRESH_MEAN_C, THRESH_BINARY, 15, 8);

    const string gt_path = cvtest::findDataFile("../cv/imgproc/adaptive_threshold1.png");
    Mat gt = imread(gt_path, IMREAD_GRAYSCALE);
    EXPECT_EQ(0, cv::norm(result, gt, NORM_INF));
}

TEST(Imgproc_AdaptiveThreshold, mean_inv)
{
    const string input_path = cvtest::findDataFile("../cv/shared/baboon.png");
    Mat input = imread(input_path, IMREAD_GRAYSCALE);
    Mat result;

    cv::adaptiveThreshold(input, result, 255, ADAPTIVE_THRESH_MEAN_C, THRESH_BINARY_INV, 15, 8);

    const string gt_path = cvtest::findDataFile("../cv/imgproc/adaptive_threshold1.png");
    Mat gt = imread(gt_path, IMREAD_GRAYSCALE);
    gt = Mat(gt.rows, gt.cols, CV_8UC1, cv::Scalar(255)) - gt;
    EXPECT_EQ(0, cv::norm(result, gt, NORM_INF));
}

TEST(Imgproc_AdaptiveThreshold, gauss)
{
    const string input_path = cvtest::findDataFile("../cv/shared/baboon.png");
    Mat input = imread(input_path, IMREAD_GRAYSCALE);
    Mat result;

    cv::adaptiveThreshold(input, result, 200, ADAPTIVE_THRESH_GAUSSIAN_C, THRESH_BINARY, 21, -5);

    const string gt_path = cvtest::findDataFile("../cv/imgproc/adaptive_threshold2.png");
    Mat gt = imread(gt_path, IMREAD_GRAYSCALE);
    EXPECT_EQ(0, cv::norm(result, gt, NORM_INF));
}

TEST(Imgproc_AdaptiveThreshold, gauss_inv)
{
    const string input_path = cvtest::findDataFile("../cv/shared/baboon.png");
    Mat input = imread(input_path, IMREAD_GRAYSCALE);
    Mat result;

    cv::adaptiveThreshold(input, result, 200, ADAPTIVE_THRESH_GAUSSIAN_C, THRESH_BINARY_INV, 21, -5);

    const string gt_path = cvtest::findDataFile("../cv/imgproc/adaptive_threshold2.png");
    Mat gt = imread(gt_path, IMREAD_GRAYSCALE);
    gt = Mat(gt.rows, gt.cols, CV_8UC1, cv::Scalar(200)) - gt;
    EXPECT_EQ(0, cv::norm(result, gt, NORM_INF));
}

typedef testing::TestWithParam< tuple<perf::MatDepth, int> > Imgproc_Threshold_Unsupported_Depth;

// UMat input must be rejected for the same depths as Mat input
TEST_P(Imgproc_Threshold_Unsupported_Depth, umat)
{
    const int type = CV_MAKETYPE(get<0>(GetParam()), 1);
    const int threshType = get<1>(GetParam());

    Mat src = Mat::zeros(64, 64, type), dst;
    EXPECT_THROW(cv::threshold(src, dst, 3, 10, threshType), cv::Exception);

    UMat usrc = src.getUMat(ACCESS_READ), udst;
    EXPECT_THROW(cv::threshold(usrc, udst, 3, 10, threshType), cv::Exception);

    UMat umask(src.size(), CV_8UC1, Scalar::all(255)), udst_masked(src.size(), type, Scalar::all(0));
    EXPECT_THROW(cv::thresholdWithMask(usrc, udst_masked, umask, 3, 10, threshType), cv::Exception);
}

INSTANTIATE_TEST_CASE_P(/*nothing*/, Imgproc_Threshold_Unsupported_Depth,
    testing::Combine(
        testing::Values(CV_16F, CV_16BF, CV_Bool, CV_64U, CV_64S, CV_32U),//depth
        testing::Values(THRESH_BINARY, THRESH_TRUNC)// threshTypes
    )
);

// A 0D Mat holds one element and has no rows. threshold must handle it like the same element as a 1x1 matrix.
typedef testing::TestWithParam<perf::MatDepth> Imgproc_Threshold_0D;

TEST_P(Imgproc_Threshold_0D, regression)
{
    const int depth = GetParam();
    double v = 7;
    const Mat v64(0, nullptr, CV_64F, &v);
    Mat src;
    v64.convertTo(src, depth);
    ASSERT_EQ(0, src.dims);
    const Mat src2d = src.reshape(0, 1);
    ASSERT_EQ(2, src2d.dims);

    for (int type : {THRESH_BINARY, THRESH_BINARY_INV, THRESH_TRUNC, THRESH_TOZERO, THRESH_TOZERO_INV})
    {
        for (double thresh : {5., 9.})
        {
            Mat dst, expected;
            double t = 0;
            ASSERT_NO_THROW(t = cv::threshold(src, dst, thresh, 10, type)) << "type=" << type << " thresh=" << thresh;
            const double expectedT = cv::threshold(src2d, expected, thresh, 10, type);
            EXPECT_EQ(expectedT, t);
            EXPECT_EQ(0, cvtest::norm(dst, expected, NORM_INF)) << "type=" << type << " thresh=" << thresh;

            uchar m = 255;
            const Mat mask(0, nullptr, CV_8U, &m);
            Mat dstMasked = Mat::zeros(1, 1, src.type());
            ASSERT_NO_THROW(cv::thresholdWithMask(src, dstMasked, mask, thresh, 10, type)) << "type=" << type;
            EXPECT_EQ(0, cvtest::norm(dstMasked, expected, NORM_INF)) << "masked, type=" << type << " thresh=" << thresh;
        }
    }

    if (depth == CV_8U)
    {
        for (int autoType : {THRESH_OTSU, THRESH_TRIANGLE})
        {
            Mat dst, expected;
            double t = 0;
            ASSERT_NO_THROW(t = cv::threshold(src, dst, 0, 255, THRESH_BINARY | autoType)) << "auto=" << autoType;
            EXPECT_EQ(cv::threshold(src2d, expected, 0, 255, THRESH_BINARY | autoType), t);
            EXPECT_EQ(0, cvtest::norm(dst, expected, NORM_INF)) << "auto=" << autoType;
        }
    }
}

INSTANTIATE_TEST_CASE_P(/*nothing*/, Imgproc_Threshold_0D, testing::Values(CV_8U, CV_16S, CV_16U, CV_32F, CV_64F));

typedef testing::TestWithParam<std::tuple<int, int, int> > Imgproc_Threshold_Masked_OutOfRange;

TEST_P(Imgproc_Threshold_Masked_OutOfRange, preserves_unmasked_pixels)
{
    const int depth = get<0>(GetParam());
    const int cn = get<1>(GetParam());
    const int threshType = get<2>(GetParam());

    const Size sz(16, 16);
    Mat src(sz, CV_MAKETYPE(depth, cn));
    cv::randu(src, cv::Scalar::all(depth == CV_16S ? -100 : 0), cv::Scalar::all(200));

    Mat mask = Mat::zeros(sz, CV_8UC1);
    mask(Rect(4, 4, 8, 8)).setTo(255);

    const double minThresh = depth == CV_16S ? (double)SHRT_MIN - 1.0 : -1.0;
    const double maxThresh = depth == CV_8U ? 255.0 : depth == CV_16S ? (double)SHRT_MAX : (double)USHRT_MAX;
    const Scalar sentinel = Scalar::all(42);

    for (double thresh : { minThresh, maxThresh })
    {
        Mat dst(sz, src.type(), sentinel);
        cv::thresholdWithMask(src, dst, mask, thresh, 100, threshType);

        Mat ref(sz, src.type(), sentinel);
        Mat fullThresh;
        cv::threshold(src, fullThresh, thresh, 100, threshType);
        fullThresh.copyTo(ref, mask);

        // Unmasked pixels must remain at the sentinel value, masked pixels must match threshold()
        Mat unmaskedMask;
        cv::bitwise_not(mask, unmaskedMask);
        EXPECT_EQ(0, cvtest::norm(dst, Mat(sz, src.type(), sentinel), NORM_INF, unmaskedMask))
            << "unmasked modified: depth=" << depth << " cn=" << cn << " type=" << threshType << " thresh=" << thresh;
        EXPECT_EQ(0, cvtest::norm(dst, ref, NORM_INF, mask))
            << "masked mismatch: depth=" << depth << " cn=" << cn << " type=" << threshType << " thresh=" << thresh;
    }
}

INSTANTIATE_TEST_CASE_P(/*nothing*/, Imgproc_Threshold_Masked_OutOfRange,
    testing::Combine(
        testing::Values(CV_8U, CV_16S, CV_16U),
        testing::Values(1, 3),
        testing::Values(THRESH_BINARY, THRESH_BINARY_INV, THRESH_TRUNC, THRESH_TOZERO, THRESH_TOZERO_INV)
    )
);

template <typename T>
static void refThreshWithMask(const Mat& src, Mat& dst, const Mat& mask, T thresh, T maxval, int type)
{
    const int cn = src.channels();
    for (int r = 0; r < src.rows; ++r)
    {
        const T* srow = src.ptr<T>(r);
        T* drow = dst.ptr<T>(r);
        const uchar* mrow = mask.ptr<uchar>(r);
        for (int x = 0; x < src.cols; ++x)
        {
            if (mrow[x] != 0)
            {
                for (int c = 0; c < cn; ++c)
                {
                    const T v = srow[x * cn + c];
                    T out = v;
                    switch (type)
                    {
                    case THRESH_BINARY:     out = v > thresh ? maxval : T(0); break;
                    case THRESH_BINARY_INV: out = v <= thresh ? maxval : T(0); break;
                    case THRESH_TRUNC:      out = std::min(v, thresh); break;
                    case THRESH_TOZERO:     out = v > thresh ? v : T(0); break;
                    case THRESH_TOZERO_INV: out = v <= thresh ? v : T(0); break;
                    default: break;
                    }
                    drow[x * cn + c] = out;
                }
            }
        }
    }
}

typedef testing::TestWithParam<std::tuple<int, int, int> > Imgproc_Threshold_Masked_Comprehensive;

TEST_P(Imgproc_Threshold_Masked_Comprehensive, channels_tails_non255_inplace)
{
    const int depth = get<0>(GetParam());
    const int cn = get<1>(GetParam());
    const int threshType = get<2>(GetParam());

    const double thresh = depth == CV_8U ? 127.0 : depth == CV_16U ? 30000.0 : depth == CV_16S ? -123.0 : 0.0;
    const double maxval = depth == CV_8U ? 211.0 : depth == CV_16U ? 54321.0 : depth == CV_16S ? 12345.0 : 42.5;
    const int widths[] = {1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 65};

    RNG rng(123456 + depth * 101 + cn * 17 + threshType);
    for (int width : widths)
    {
        for (int useROI = 0; useROI <= 1; ++useROI)
        {
            const Size sz(width, 5);
            const Size fullSz = useROI ? Size(width + 5, sz.height + 3) : sz;
            const Rect roi(useROI ? 2 : 0, useROI ? 1 : 0, sz.width, sz.height);

            Mat srcFull(fullSz, CV_MAKETYPE(depth, cn));
            Mat initFull(fullSz, CV_MAKETYPE(depth, cn));
            Mat srcFlat = srcFull.reshape(1);
            Mat initFlat = initFull.reshape(1);
            rng.fill(srcFlat, RNG::UNIFORM, Scalar::all(depth == CV_16S || depth == CV_32F || depth == CV_64F ? -500 : 0),
                     Scalar::all(depth == CV_8U ? 256 : 50000));
            rng.fill(initFlat, RNG::UNIFORM, Scalar::all(10), Scalar::all(200));

            Mat maskFull(fullSz, CV_8UC1);
            for (int r = 0; r < fullSz.height; ++r)
            {
                uchar* mp = maskFull.ptr<uchar>(r);
                for (int c = 0; c < fullSz.width; ++c)
                {
                    const int k = (r * 31 + c * 17 + width) % 6;
                    static const uchar maskVals[6] = {0, 1, 2, 0, 127, 255};
                    mp[c] = maskVals[k];
                }
            }

            Mat src = srcFull(roi);
            Mat mask = maskFull(roi);
            Mat dstFull = initFull.clone();
            Mat dst = dstFull(roi);
            Mat refFull = initFull.clone();
            Mat ref = refFull(roi);

            cv::thresholdWithMask(src, dst, mask, thresh, maxval, threshType);

            if (depth == CV_8U)       refThreshWithMask<uchar>(src, ref, mask, (uchar)thresh, (uchar)maxval, threshType);
            else if (depth == CV_16U) refThreshWithMask<ushort>(src, ref, mask, (ushort)thresh, (ushort)maxval, threshType);
            else if (depth == CV_16S) refThreshWithMask<short>(src, ref, mask, (short)thresh, (short)maxval, threshType);
            else if (depth == CV_32F) refThreshWithMask<float>(src, ref, mask, (float)thresh, (float)maxval, threshType);
            else if (depth == CV_64F) refThreshWithMask<double>(src, ref, mask, thresh, maxval, threshType);

            ASSERT_EQ(0, cvtest::norm(dstFull, refFull, NORM_INF))
                << "depth=" << depth << " cn=" << cn << " type=" << threshType << " w=" << width << " roi=" << useROI;

            // Verify in-place (src == dst) preserves unmasked pixels and matches reference
            if (!useROI)
            {
                Mat inplace = src.clone();
                Mat refInplace = src.clone();
                cv::thresholdWithMask(inplace, inplace, mask, thresh, maxval, threshType);
                if (depth == CV_8U)       refThreshWithMask<uchar>(src, refInplace, mask, (uchar)thresh, (uchar)maxval, threshType);
                else if (depth == CV_16U) refThreshWithMask<ushort>(src, refInplace, mask, (ushort)thresh, (ushort)maxval, threshType);
                else if (depth == CV_16S) refThreshWithMask<short>(src, refInplace, mask, (short)thresh, (short)maxval, threshType);
                else if (depth == CV_32F) refThreshWithMask<float>(src, refInplace, mask, (float)thresh, (float)maxval, threshType);
                else if (depth == CV_64F) refThreshWithMask<double>(src, refInplace, mask, thresh, maxval, threshType);
                ASSERT_EQ(0, cvtest::norm(inplace, refInplace, NORM_INF))
                    << "in-place depth=" << depth << " cn=" << cn << " type=" << threshType << " w=" << width;
            }
        }
    }
}

INSTANTIATE_TEST_CASE_P(/*nothing*/, Imgproc_Threshold_Masked_Comprehensive,
    testing::Combine(
        testing::Values(CV_8U, CV_16U, CV_16S, CV_32F, CV_64F),
        testing::Values(1, 2, 3, 4, 5),
        testing::Values(THRESH_BINARY, THRESH_BINARY_INV, THRESH_TRUNC, THRESH_TOZERO, THRESH_TOZERO_INV)
    )
);

TEST(Imgproc_Threshold, masked_float_specials_and_bad_type)
{
    const int types[] = {THRESH_BINARY, THRESH_BINARY_INV, THRESH_TRUNC, THRESH_TOZERO, THRESH_TOZERO_INV};
    const float fvals[] = {
        -std::numeric_limits<float>::infinity(), -10.0f, -0.0f, +0.0f, 10.0f,
        std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()
    };
    const int n = 35; // exercises both 4-vector and 1-vector SIMD plus scalar tail
    Mat src32(1, n, CV_32FC1), src64(1, n, CV_64FC1), mask(1, n, CV_8UC1);
    for (int i = 0; i < n; ++i)
    {
        float v = fvals[i % 7];
        src32.at<float>(0, i) = v;
        src64.at<double>(0, i) = (double)v;
        mask.at<uchar>(0, i) = (i % 3 == 0) ? 0 : (uchar)((i % 5) + 1);
    }

    for (int t : types)
    {
        Mat dst32(1, n, CV_32FC1, Scalar::all(7.5)), ref32 = dst32.clone();
        cv::thresholdWithMask(src32, dst32, mask, 0.0, 42.0, t);
        refThreshWithMask<float>(src32, ref32, mask, 0.0f, 42.0f, t);
        ASSERT_EQ(0, std::memcmp(dst32.data, ref32.data, (size_t)n * sizeof(float))) << "CV_32F bit mismatch type=" << t;

        Mat dst64(1, n, CV_64FC1, Scalar::all(7.5)), ref64 = dst64.clone();
        cv::thresholdWithMask(src64, dst64, mask, 0.0, 42.0, t);
        refThreshWithMask<double>(src64, ref64, mask, 0.0, 42.0, t);
        ASSERT_EQ(0, std::memcmp(dst64.data, ref64.data, (size_t)n * sizeof(double))) << "CV_64F bit mismatch type=" << t;
    }

    Mat badSrc(4, 4, CV_8UC1, Scalar::all(5)), badDst(4, 4, CV_8UC1, Scalar::all(0)), badMask(4, 4, CV_8UC1, Scalar::all(1));
    EXPECT_THROW(cv::thresholdWithMask(badSrc, badDst, badMask, 10, 255, 5), cv::Exception);
}

}} // namespace
