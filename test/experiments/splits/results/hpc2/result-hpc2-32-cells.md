
### v2 (dense grid): 518 shapes, 1050 units, 264 cells
| case | units | geo-mean best/old | max | > 5 % | winner corner / inner / fewer threads |
|---|---|---|---|---|---|
| 8 | 924 | 1.315 | 16.18 | 540 | 0 / 157 / 383 |
| 6/7 | 126 | 1.968 | 88.80 | 80 | 16 / 17 / 47 |

### v3 (covering set): 49 shapes, 670 units, 264 cells
| case | units | geo-mean best/old | max | > 5 % | winner corner / inner / fewer threads |
|---|---|---|---|---|---|
| 8 | 586 | 1.312 | 11.23 | 310 | 0 / 112 / 198 |
| 6/7 | 84 | 1.702 | 16.50 | 44 | 6 / 12 / 26 |

Cells in both sets: 264 of 264
same winner class: 164 (62%), median gain within 10 %: 107 (41%)

Cells where the sets disagree on the winner (median gain v2 / v3):
  ('6/7', 1, 0, 1): v2 corner 1.32  v3 fewer 2.43
  ('6/7', 1, 1, 1): v2 fewer 5.93  v3 corner 1.54
  ('6/7', 1, 2, 1): v2 fewer 2.46  v3 corner 1.00
  ('6/7', 2, 0, 0): v2 corner 3.00  v3 inner 2.31
  ('6/7', 2, 0, 1): v2 fewer 1.56  v3 corner 1.05
  ('6/7', 2, 0, 2): v2 corner 1.60  v3 fewer 1.10
  ('6/7', 2, 1, 0): v2 corner 2.79  v3 inner 6.75
  ('6/7', 2, 1, 1): v2 fewer 1.36  v3 corner 1.06
  ('6/7', 2, 2, 0): v2 inner 1.97  v3 fewer 5.08
  ('6/7', 2, 2, 1): v2 fewer 1.96  v3 corner 1.00
  ('6/7', 2, 2, 2): v2 fewer 1.54  v3 corner 2.12
  ('6/7', 3, 1, 2): v2 fewer 6.93  v3 corner 1.00
  ('6/7', 3, 2, 1): v2 corner 1.00  v3 fewer 1.56
  ('6/7', 3, 2, 3): v2 corner 1.00  v3 fewer 1.68
  ('6/7', 4, 0, 0): v2 inner 11.65  v3 fewer 11.32
  ('6/7', 4, 0, 1): v2 fewer 1.25  v3 corner 1.00
  ('6/7', 4, 1, 2): v2 corner 1.00  v3 inner 1.19
  ('6/7', 4, 2, 1): v2 corner 1.00  v3 fewer 1.59
  ('6/7', 4, 2, 2): v2 fewer 1.10  v3 corner 1.00
  ('6/7', 4, 2, 3): v2 fewer 1.35  v3 corner 1.03
  ('8', 1, 1, 1, 0): v2 fewer 1.07  v3 corner 2.17
  ('8', 1, 2, 0, 1): v2 fewer 1.07  v3 corner 1.00
  ('8', 1, 2, 1, 0): v2 fewer 1.38  v3 inner 3.15
  ('8', 1, 2, 1, 1): v2 fewer 1.47  v3 corner 1.00
  ('8', 1, 2, 2, 1): v2 fewer 1.11  v3 corner 1.00
  ('8', 1, 2, 2, 2): v2 fewer 1.46  v3 corner 1.00
  ('8', 1, 3, 1, 0): v2 fewer 2.52  v3 inner 2.47
  ('8', 1, 3, 1, 1): v2 corner 1.00  v3 inner 1.06
  ('8', 1, 3, 1, 2): v2 fewer 1.13  v3 corner 1.28
  ('8', 1, 3, 2, 0): v2 fewer 2.51  v3 inner 4.68
  ('8', 1, 3, 2, 2): v2 fewer 1.95  v3 corner 1.00
  ('8', 1, 4, 0, 1): v2 corner 1.02  v3 inner 1.48
  ('8', 1, 4, 1, 0): v2 fewer 2.57  v3 inner 2.52
  ('8', 1, 4, 2, 0): v2 fewer 2.42  v3 inner 2.52
  ('8', 1, 4, 2, 2): v2 fewer 1.62  v3 corner 1.07
  ('8', 1, 4, 2, 3): v2 fewer 1.07  v3 corner 1.00
  ('8', 1, 5, 1, 2): v2 corner 1.00  v3 inner 1.08
  ('8', 1, 5, 2, 2): v2 inner 1.50  v3 corner 1.14
  ('8', 2, 2, 0, 0): v2 inner 5.46  v3 fewer 8.45
  ('8', 2, 2, 2, 0): v2 inner 5.17  v3 fewer 8.70
  ('8', 2, 2, 2, 1): v2 fewer 2.72  v3 inner 2.25
  ('8', 2, 3, 0, 2): v2 corner 1.00  v3 inner 1.34
  ('8', 2, 3, 2, 2): v2 fewer 3.74  v3 inner 2.32
  ('8', 2, 3, 2, 3): v2 corner 1.02  v3 fewer 2.26
  ('8', 2, 4, 0, 1): v2 inner 1.26  v3 fewer 1.42
  ('8', 2, 4, 2, 3): v2 fewer 2.07  v3 inner 1.72
  ('8', 3, 0, 0, 0): v2 fewer 1.09  v3 corner 1.00
  ('8', 3, 0, 0, 2): v2 corner 1.05  v3 fewer 1.19
  ('8', 3, 0, 1, 0): v2 fewer 1.07  v3 corner 1.00
  ('8', 3, 0, 1, 1): v2 fewer 1.46  v3 corner 1.00
  ('8', 3, 0, 1, 2): v2 fewer 1.48  v3 corner 1.00
  ('8', 3, 1, 0, 1): v2 corner 1.00  v3 fewer 1.08
  ('8', 3, 1, 1, 0): v2 inner 1.33  v3 corner 1.00
  ('8', 3, 1, 1, 1): v2 fewer 1.12  v3 corner 1.00
  ('8', 3, 1, 2, 1): v2 fewer 1.32  v3 corner 1.19
  ('8', 3, 1, 2, 2): v2 fewer 1.39  v3 corner 1.35
  ('8', 3, 2, 0, 0): v2 inner 1.07  v3 corner 1.02
  ('8', 3, 2, 0, 2): v2 corner 1.00  v3 fewer 1.22
  ('8', 3, 2, 1, 0): v2 inner 1.08  v3 corner 1.00
  ('8', 3, 2, 2, 0): v2 inner 1.68  v3 corner 1.00
  ('8', 3, 2, 2, 1): v2 fewer 1.15  v3 corner 1.00
  ('8', 3, 2, 2, 3): v2 fewer 1.53  v3 corner 1.09
  ('8', 3, 3, 2, 1): v2 inner 1.41  v3 corner 1.00
  ('8', 3, 3, 2, 2): v2 fewer 1.23  v3 corner 1.00
  ('8', 3, 3, 2, 3): v2 fewer 1.14  v3 corner 1.00
  ('8', 3, 4, 1, 2): v2 corner 1.00  v3 inner 1.22
  ('8', 3, 4, 2, 2): v2 inner 1.40  v3 corner 1.00
  ('8', 4, 0, 1, 0): v2 corner 1.00  v3 inner 1.25
  ('8', 4, 0, 2, 2): v2 fewer 1.14  v3 corner 1.00
  ('8', 4, 1, 0, 1): v2 corner 1.03  v3 fewer 1.49
  ('8', 4, 1, 1, 1): v2 corner 1.05  v3 fewer 1.49
  ('8', 4, 1, 1, 2): v2 corner 1.00  v3 fewer 1.24
  ('8', 4, 1, 2, 0): v2 inner 1.31  v3 corner 2.16
  ('8', 4, 1, 2, 1): v2 fewer 1.24  v3 corner 1.36
  ('8', 4, 2, 1, 0): v2 inner 1.14  v3 corner 1.03
  ('8', 4, 2, 1, 1): v2 fewer 1.24  v3 corner 1.00
  ('8', 4, 2, 2, 0): v2 inner 1.77  v3 fewer 2.27
  ('8', 4, 2, 2, 1): v2 fewer 1.31  v3 corner 1.25
  ('8', 4, 2, 2, 2): v2 fewer 1.12  v3 corner 1.00
  ('8', 4, 3, 1, 2): v2 corner 1.00  v3 inner 1.25
  ('8', 4, 4, 2, 2): v2 inner 1.97  v3 corner 1.92
  ('8', 5, 0, 0, 0): v2 corner 1.00  v3 inner 1.20
  ('8', 5, 0, 0, 1): v2 corner 1.00  v3 fewer 1.14
  ('8', 5, 1, 0, 1): v2 fewer 1.44  v3 corner 1.00
  ('8', 5, 1, 1, 0): v2 inner 1.82  v3 fewer 2.01
  ('8', 5, 1, 2, 0): v2 inner 1.14  v3 fewer 2.02
  ('8', 5, 1, 2, 2): v2 corner 1.00  v3 fewer 1.12
  ('8', 5, 2, 0, 2): v2 corner 1.00  v3 fewer 1.13
  ('8', 5, 2, 2, 1): v2 fewer 1.36  v3 corner 1.00
  ('8', 5, 2, 2, 2): v2 fewer 1.14  v3 corner 1.00
  ('8', 5, 2, 2, 3): v2 fewer 1.06  v3 inner 1.11
  ('8', 5, 3, 2, 2): v2 inner 1.50  v3 corner 1.66
  ('8', 5, 3, 2, 3): v2 inner 1.20  v3 corner 1.03
  ('8', 6, 0, 0, 2): v2 corner 1.06  v3 fewer 1.12
  ('8', 6, 0, 1, 1): v2 fewer 1.13  v3 corner 1.05
  ('8', 6, 1, 2, 0): v2 fewer 1.34  v3 inner 1.72
  ('8', 6, 1, 2, 1): v2 corner 1.00  v3 fewer 1.33
  ('8', 6, 1, 2, 2): v2 corner 1.00  v3 fewer 1.08
  ('8', 6, 2, 2, 3): v2 corner 1.00  v3 inner 1.08
  ('8', 6, 3, 2, 3): v2 inner 1.63  v3 corner 1.00

Top units of v3 by gain:
  256x16x4x512x16    q=1 m=1    r=0 16.50x  16x1 T=16 chunks=16 calls=16 gemm 0x256x1
  32x2048x4x16x32    q=1 m=1    r=0 14.84x  16x2 T=32 chunks=16 calls=16 gemm 0x32x1
  32x16x64x256x16    q=1 m=1    r=0 14.12x  16x2 T=32 chunks=16 calls=16 gemm 0x32x1
  32x16x64x256x4     q=1 m=1    r=0 12.98x  16x1 T=16 chunks=16 calls=16 gemm 0x32x1
  512x32x4x128x2     q=1 m=1    r=0 12.05x  16x2 T=32 chunks=16 calls=16 gemm 0x512x1
  1024x4x16x256x4    q=1 m=1    r=0 12.02x  16x1 T=16 chunks=16 calls=16 gemm 0x1024x1
  2048x8x16x64x2     q=1 m=1    r=0 12.02x  16x2 T=32 chunks=16 calls=16 gemm 0x2048x1
  32x16x64x256x16    q=5 m=1    r=0 11.32x  16x1 T=16 chunks=16 calls=16 gemm 0x16x1
  256x16x4x512x16    q=4 m=1    r=3 11.23x  16x2 T=32 chunks=1 calls=16 gemm 16384x512x1
  2048x8x16x64x2     q=5 m=1    r=0 10.77x  16x2 T=32 chunks=16 calls=16 gemm 0x2x1
  32x2048x128x4x4    q=3 m=1    r=2 10.67x  16x1 T=16 chunks=1 calls=16 gemm 65536x128x1
  32x8x4x512x16      q=1 m=1    r=0 10.52x  16x2 T=32 chunks=16 calls=16 gemm 0x32x1
