# MATH 3B Reel 7: Code It

**Theme (Group 4):** Polynomial Interpolation, "Finding the missing equation"

A Python program that finds the quadratic `f(x) = ax² + bx + c` passing through three points,
using our own `determinant()`, `rref()` and `inverse()` functions, and checks every result against NumPy.

## Shared system

Points: (1, 4), (2, 7), (3, 14)

```
A = [1 1 1]     X = [a]     B = [ 4]
    [4 2 1]         [b]         [ 7]
    [9 3 1]         [c]         [14]
```

Solution: a = 2, b = −3, c = 5, so **f(x) = 2x² − 3x + 5**

## Files

| File | What it does |
|---|---|
| `reel7_interpolation.py` | Main program: own `determinant()`, `rref()`, `inverse()`, `rank()`, interpolation, singular case, NumPy checks |

## How to run

```
pip install numpy
python reel7_interpolation.py
```

The program asks for x-values and y-values. Press **Enter** on both questions to use the shared system,
or type your own (numbers separated by spaces, fractions like `1/2` allowed).

```
Enter the x-values (Enter = 1 2 3): 1 2 3
Enter the y-values (Enter = 4 7 14): 4 7 14
```

## What it shows

1. The points turned into `A X = B`
2. `determinant()` vs `np.linalg.det`
3. `rref()` on `[A | B]` with every row operation printed (e.g. `−4r₁ + r₂ → r₂`)
4. `inverse()` using `[A | I]` vs `np.linalg.inv`
5. `X = A⁻¹B`, which gives the missing equation
6. Singular case: two points with the same x give `det = 0`, `rank < 3`, and `inverse()` reports that no inverse exists

## NumPy verification

- `determinant()` is compared with `np.linalg.det`
- `rref()` is checked two ways: the left block is the identity, and the last column equals `np.linalg.solve`
- `inverse()` is compared with `np.linalg.inv`
- `rank()` is compared with `np.linalg.matrix_rank`

## Notes

- Works for any number of points as long as the x-values are different.
- If two points share the same x, the matrix is singular and no single polynomial fits (this is expected).
