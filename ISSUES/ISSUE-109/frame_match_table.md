# Part B — original-vs-dubbed frame/timing forensics

start_delta = dub_onset - orig_onset (negative = dub starts before the mouth moves)
end_delta   = dub_offset - orig_offset (negative = dub ended while mouth still talks)

{
 "median_abs_start_delta_s": 0.031,
 "median_end_delta_s": 0.018,
 "median_end_deficit_s": 0.351,
 "lines_end_deficit_gt_150ms": 18,
 "lines_start_delta_gt_150ms": 9,
 "median_mouth_residual_s": 0.35,
 "lines_residual_gt_300ms": 25,
 "mean_overlap": 0.671
}

| seg | speaker | orig on-off | dub on-off | start_delta | end_delta | mouth_residual s | overlap | text |
|---|---|---|---|---|---|---|---|---|
| seg_0030 | SPEAKER_15 | 84.42-89.70 | 84.46-88.16 | 0.033 | -1.547 | 1.340 | 0.41 | This means GS&S can't take care of it. |
| seg_0013 | SPEAKER_07 | 40.80-43.70 | 40.81-42.49 | 0.011 | -1.209 | 1.140 | 0.49 | He was the best fighter in Blackstone Secu |
| seg_0003 | SPEAKER_07 | 10.54-13.06 | 10.57-12.03 | 0.032 | -1.028 | 0.880 | 0.51 | Can I say something, ma'am? |
| seg_0037 | SPEAKER_19 | 102.98-104.78 | 103.00-104.12 | 0.018 | -0.662 | 0.840 | 0.48 | I will find her! |
| seg_0032 | SPEAKER_05 | 93.04-97.32 | 92.86-97.36 | -0.177 | 0.043 | 1.480 | 0.59 | No, there's no one who doesn't die after g |
| seg_0027 | SPEAKER_01 | 73.70-76.40 | 73.76-75.76 | 0.060 | -0.640 | 0.740 | 0.74 | Rumor has it he went to IS. |
| seg_0015 | SPEAKER_15 | 46.89-48.77 | 46.88-48.04 | -0.007 | -0.727 | 0.580 | 0.59 | Best fighter in Blackstone? |
| seg_0007 | SPEAKER_01 | 23.67-25.85 | 23.88-25.08 | 0.211 | -0.769 | 0.500 | 0.67 | He's not someone 'GS' can catch. |
| seg_0009 | SPEAKER_03 | 30.61-32.52 | 30.63-31.75 | 0.029 | -0.771 | 0.480 | 0.72 | JSS is not incompetent. |
| seg_0020 | SPEAKER_07 | 53.64-56.64 | 53.66-56.36 | 0.015 | -0.285 | 0.960 | 0.49 | One of the best mercenaries who worked in  |
| seg_0034 | SPEAKER_03 | 98.28-101.26 | 97.90-100.62 | -0.380 | -0.640 | 0.600 | 0.71 | Can you at least tell me what material it  |
| seg_0012 | SPEAKER_01 | 37.96-40.32 | 37.97-39.87 | 0.015 | -0.445 | 0.740 | 0.70 | Falsely accused and dishonored by special  |
| seg_0046 | SPEAKER_07 | 120.78-123.42 | 120.81-123.27 | 0.027 | -0.153 | 0.840 | 0.62 | We'd lose him. Catch him. |
| seg_0026 | SPEAKER_01 | 71.48-72.66 | 71.51-72.17 | 0.028 | -0.492 | 0.500 | 0.47 | Wanted by Interpol too. |
| seg_0005 | SPEAKER_03 | 18.74-20.10 | 18.75-19.71 | 0.007 | -0.393 | 0.520 | 0.69 | It's impossible to catch him. |
| seg_0049 | SPEAKER_15 | 126.33-129.19 | 126.37-129.43 | 0.046 | 0.246 | 0.800 | 0.47 | Why not protect the parliament member too? |
| seg_0021 | SPEAKER_03 | 58.97-61.12 | 59.00-61.20 | 0.031 | 0.071 | 0.660 | 0.63 | Did someone hire him? No, that's not it. |
| seg_0006 | SPEAKER_01 | 20.46-23.80 | 20.48-23.80 | 0.017 | -0.003 | 0.620 | 0.79 | He's one of the men I trained when I was a |
| seg_0033 | SPEAKER_03 | 97.88-99.00 | 97.91-98.65 | 0.029 | -0.351 | 0.260 | 0.83 | I'll catch him myself. |
| seg_0023 | SPEAKER_07 | 64.46-66.36 | 64.48-66.52 | 0.021 | 0.161 | 0.600 | 0.46 | He's a fugitive now. |
| seg_0028 | SPEAKER_07 | 76.89-80.39 | 76.89-80.43 | 0.000 | 0.040 | 0.600 | 0.69 | I had to watch my CCTV to know if he was h |
| seg_0025 | SPEAKER_01 | 68.04-70.42 | 68.05-70.33 | 0.006 | -0.094 | 0.500 | 0.75 | Fired from Blackstone. Interpol also issue |
| seg_0019 | SPEAKER_07 | 50.14-52.58 | 50.19-52.63 | 0.052 | 0.052 | 0.560 | 0.71 | It's a private military company operating  |
| seg_0045 | SPEAKER_07 | 118.15-120.01 | 118.14-120.18 | -0.012 | 0.168 | 0.520 | 0.61 | It's not worth wasting him. |
| seg_0040 | SPEAKER_03 | 107.76-109.70 | 107.79-109.59 | 0.034 | -0.106 | 0.400 | 0.77 | Take care of it yourself when you get the  |
| seg_0010 | SPEAKER_03 | 33.46-34.68 | 33.47-34.83 | 0.010 | 0.150 | 0.440 | 0.48 | He's quite talented. |
| seg_0022 | SPEAKER_03 | 62.74-63.84 | 62.71-63.67 | -0.032 | -0.172 | 0.240 | 0.80 | How are you sure? |
| seg_0017 | SPEAKER_15 | 49.06-49.22 | 48.78-48.96 | -0.286 | -0.266 | 0.040 | 0.75 | Yes. |
| seg_0042 | SPEAKER_03 | 113.68-113.70 | 113.00-113.42 | -0.680 | -0.280 | 0.020 | 0.00 | Okay, got that. |
| seg_0044 | SPEAKER_01 | 116.34-117.42 | 116.39-117.71 | 0.046 | 0.286 | 0.300 | 0.76 | Please, give us another chance. |
| seg_0024 | SPEAKER_01 | 67.14-67.52 | 67.17-67.45 | 0.028 | -0.072 | 0.220 | 0.72 | Fugitive? |
| seg_0001 | SPEAKER_07 | 6.12-6.86 | 6.15-6.77 | 0.031 | -0.089 | 0.160 | 0.82 | I apologize, lady. |
| seg_0008 | SPEAKER_15 | 28.49-29.01 | 28.53-29.13 | 0.038 | 0.118 | 0.220 | 0.45 | So. |
| seg_0041 | SPEAKER_19 | 112.99-113.27 | 113.01-113.41 | 0.021 | 0.141 | 0.160 | 0.65 | Here you go, ma'am. |
| seg_0000 | SPEAKER_03 | 1.32-2.10 | 1.34-2.06 | 0.020 | -0.040 | 0.100 | 0.83 | You still want that? |
| seg_0039 | SPEAKER_03 | 106.42-106.96 | 106.48-107.14 | 0.059 | 0.179 | 0.140 | 0.77 | Yes, ma'am. |
| seg_0016 | SPEAKER_15 | 48.48-48.76 | 48.65-48.73 | 0.169 | -0.031 | 0.080 | 0.71 | PMC right? |
| seg_0043 | SPEAKER_01 | 115.00-115.34 | 115.01-115.39 | 0.007 | 0.047 | 0.100 | 0.74 | Ma'am. |
| seg_0011 | SPEAKER_01 | 36.13-36.85 | 36.16-36.98 | 0.030 | 0.130 | 0.080 | 0.89 | It's an excuse; it's the truth. |
| seg_0031 | SPEAKER_15 | 90.06-90.14 | 92.86-93.10 | 2.800 | 2.960 | 0.080 | 0.00 | No, Lady Samo. |
| seg_0002 | SPEAKER_19 | 6.88-7.24 | 6.88-7.32 | 0.002 | 0.082 | 0.060 | 0.87 | Sorry. |
| seg_0004 | SPEAKER_01 | 15.43-16.13 | 15.45-16.23 | 0.024 | 0.104 | 0.060 | 0.92 | There will be no such thing. |
| seg_0014 | SPEAKER_15 | 45.51-46.03 | 45.57-46.07 | 0.059 | 0.040 | 0.060 | 0.89 | Blackstone? |
| seg_0018 | SPEAKER_15 | 49.08-49.24 | 49.11-49.35 | 0.032 | 0.112 | 0.060 | 0.67 | You mean a private army? |
| seg_0029 | SPEAKER_03 | 82.40-82.58 | 82.44-82.76 | 0.033 | 0.173 | 0.060 | 0.67 | Okay, good enough. |
| seg_0038 | SPEAKER_19 | 103.97-105.21 | 104.79-105.25 | 0.821 | 0.041 | 0.060 | 0.81 | Ms. Kim. |
| seg_0047 | SPEAKER_07 | 123.06-123.82 | 123.31-124.03 | 0.251 | 0.211 | 0.060 | 0.91 | President Joe, really? |
| seg_0036 | SPEAKER_03 | 101.70-101.84 | 101.72-101.98 | 0.025 | 0.145 | 0.020 | 0.86 | Excuse me? |
| seg_0035 | SPEAKER_03 | 101.02-101.26 | 101.16-101.40 | 0.139 | 0.139 | 0.000 | 1.00 | What? |
| seg_0048 | SPEAKER_07 | 124.50-124.66 | 124.54-124.78 | 0.039 | 0.119 | 0.000 | 1.00 | Yes. |
