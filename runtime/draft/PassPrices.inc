// Generated from forced-shape passes at 1, 2, 4, 8 and 16 requests.
// MEASURED medians, scenario A 2,048, forced shapes (HY4_PASS_FORCE_ROWS); passes per cell: 1x1:27 1x2:33 1x3:36 1x4:36 1x5:30 1x6:27 2x1:27 2x2:32 2x3:36 2x4:33 2x5:27 2x6:27 4x1:27 4x2:30 4x3:36 4x4:36 4x5:31 4x6:27 8x1:51 8x2:48 8x3:52 8x4:48 16x1:146 16x2:139
// EXTRAPOLATED (past the 32-row bound, never priced by the model): 8x5 8x6 16x3 16x4 16x5 16x6
inline constexpr uint32_t kSeedLanes[]={1,2,4,8,16};
// [lane count][rows a lane - 1]: pass wall less drafting (target GPU, encode, idle, sampling), ms
inline constexpr double kSeedBase[5][6]={{34.44,49.10,54.71,56.45,64.39,68.15},{43.54,58.96,73.62,81.39,104.88,113.97},{61.13,86.21,121.38,130.97,179.08,198.85},{91.13,141.89,225.52,269.13,312.74,356.35},{151.59,315.39,479.19,642.99,806.79,970.59}};
// [lane count][rows a lane - 1]: host wall of one batched drafter forward for every lane, ms
inline constexpr double kSeedDraft[5][6]={{0.00,4.58,5.89,7.06,8.51,9.77},{0.00,5.93,8.04,9.45,12.60,14.56},{0.00,8.51,13.00,15.24,20.21,23.01},{0.00,15.03,22.70,28.57,35.09,41.66},{0.00,28.09,40.57,53.08,65.59,78.10}};
// [lane count]: time between a pass's end and the next pass's start, ms
inline constexpr double kSeedGap[5]={0.20,0.18,0.18,0.18,0.22};
// batched drafter host wall fit, rms 0.41 ms over 19 shapes: fixed + per proposal (summed) + per max proposals + per drafting request
inline constexpr double kSeedDraftFit[4]={2.0641,0.7424,0.6317,0.8429};
