// Generated from one-lane rounds logged with HY4_DRAFT_STATS.
// MEASURED: conditional acceptance of a drafted row by the drafter's probability decile (rows; depths pooled, made non-decreasing)
// and draft position 1-5 (columns, equal in the seed), (labels + 20 pseudo-labels at the decile's mean probability) / (labels + 20);
// kSeedSurvival: mean survival by depth of drafted rows under those rates.
inline constexpr double kSeedCalib[10][5]={{0.0500,0.0500,0.0500,0.0500,0.0500},{0.2504,0.2504,0.2504,0.2504,0.2504},{0.3512,0.3512,0.3512,0.3512,0.3512},{0.3512,0.3512,0.3512,0.3512,0.3512},{0.4563,0.4563,0.4563,0.4563,0.4563},{0.4563,0.4563,0.4563,0.4563,0.4563},{0.4718,0.4718,0.4718,0.4718,0.4718},{0.7517,0.7517,0.7517,0.7517,0.7517},{0.8128,0.8128,0.8128,0.8128,0.8128},{0.9441,0.9441,0.9441,0.9441,0.9441}};
inline constexpr double kSeedSurvival[5]={0.6915,0.4430,0.2755,0.2042,0.1302};
inline constexpr unsigned kSeedCalibLabels=5657;
