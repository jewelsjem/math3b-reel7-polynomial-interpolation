"""
MATH 3B - Reel 7: Code It
Theme: Polynomial Interpolation (Group 4) - "Finding the missing equation"

Own implementations of det, rref and inverse (no np.linalg inside them),
then used to fit a polynomial through points and checked against NumPy.
"""
import sys
from fractions import Fraction

import numpy as np

# make sure arrows and subscripts print correctly in the terminal
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

EPS = 1e-9   # used for display and simple checks
REL = 1e-12  # relative tolerance: "zero" means tiny compared to the column's size

SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


# ---------------------------------------------------------------
# PRETTY PRINTING (only for display; math is not affected)
# ---------------------------------------------------------------
def fmt(x):
    """3.0 -> '3', -0.0 -> '0', 0.3333 -> '1/3', tiny numbers -> '0'."""
    if abs(x) < EPS:
        return "0"
    f = Fraction(float(x)).limit_denominator(1000)
    s = str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"
    return s.replace("-", "−")


def r(i):
    """Row label with subscript: r(0) -> 'r₁'."""
    return "r" + str(i + 1).translate(SUB)


def show_matrix(M, aug=None, title=None):
    """Print a matrix with aligned columns. aug = number of columns
    after the '|' separator (for augmented matrices)."""
    M = np.atleast_2d(M)
    cells = [[fmt(v) for v in row] for row in M]
    w = max(len(c) for row in cells for c in row)
    if title:
        print(title)
    for row in cells:
        parts = [c.rjust(w) for c in row]
        if aug:
            parts.insert(len(parts) - aug, "|")
        print("[ " + "  ".join(parts) + " ]")


def coef(k):
    """Coefficient text: fractions get brackets, e.g. (−1/3)."""
    t = fmt(k)
    return f"({t})" if "/" in t else t


def op_scale(k, i):
    return f"{coef(k)}{r(i)} → {r(i)}"


def op_add(k, i, j):
    return f"{coef(k)}{r(i)} + {r(j)} → {r(j)}"


def determinant(A):
    M = np.array(A, dtype=float)
    n = M.shape[0]
    scale = np.abs(M).max(axis=0)                          # size of each column
    sign = 1
    for c in range(n):
        p = max(range(c, n), key=lambda i: abs(M[i, c]))   # biggest pivot
        if abs(M[p, c]) <= REL * scale[c]:
            return 0.0                                     # no pivot -> singular
        if p != c:
            M[[c, p]] = M[[p, c]]                          # swap rows
            sign = -sign                                   # each swap flips the sign
        for i in range(c + 1, n):
            M[i] = M[i] - (M[i, c] / M[c, c]) * M[c]       # (-k)r_c + r_i -> r_i
    return sign * float(np.prod(np.diag(M)))


def rref(A, verbose=False):
    M = np.array(A, dtype=float)
    rows, cols = M.shape
    scale = np.abs(M).max(axis=0)            # size of each column (for tolerance)
    pr = 0                                   # current pivot row
    for c in range(cols):
        if pr >= rows:
            break
        # first nonzero entry in this column (same as solving by hand)
        p = next((i for i in range(pr, rows) if abs(M[i, c]) > REL * scale[c]), None)
        if p is None:
            continue                         # no pivot in this column
        if p != pr:
            M[[pr, p]] = M[[p, pr]]
            if verbose:
                print(f"{r(pr)} ↔ {r(p)}")
        k = M[pr, c]
        if k != 1:                           # skip useless "1 × row"
            M[pr] = M[pr] / k
            if verbose:
                print(op_scale(1 / k, pr))
        for i in range(rows):                # clear the whole column
            if i != pr and M[i, c] != 0:
                f = M[i, c]
                M[i] = M[i] - f * M[pr]
                M[i, c] = 0.0                # exactly zero by construction
                if verbose:
                    print(op_add(-f, pr, i))
        pr += 1
    M[np.abs(M) <= REL * scale] = 0.0        # clean up -0.0 / rounding noise
    return M + 0.0


def rank(A):
    R = rref(A)
    return int(sum(np.any(row != 0) for row in R))


# ---------------------------------------------------------------
# 3. INVERSE by [A | I] -> [I | A^-1] (Lesson 2.2)
# ---------------------------------------------------------------
def inverse(A):
    A = np.array(A, dtype=float)
    n, m = A.shape
    if n != m:
        raise ValueError("Matrix must be square.")
    R = rref(np.hstack([A, np.eye(n)]))
    if not np.allclose(R[:, :n], np.eye(n), atol=1e-8):
        raise ValueError("Matrix is singular: no inverse.")
    return R[:, n:]


# ---------------------------------------------------------------
# THEME: polynomial interpolation
# f(x) = a x^2 + b x + c through points (x_i, y_i)
# Each point gives one equation: a x_i^2 + b x_i + c = y_i
# In matrix form  A X = B  with X = [a, b, c]
# ---------------------------------------------------------------
def build_A(xs):
    """Row i is [x_i^2, x_i, 1] (highest power first)."""
    n = len(xs)
    return np.array([[x ** (n - 1 - j) for j in range(n)] for x in xs], dtype=float)


def interpolate(xs, ys):
    """Return [a, b, c] of f(x) = a x^2 + b x + c  using  X = A^-1 B."""
    return inverse(build_A(xs)) @ np.array(ys, dtype=float)


def show_poly(coeffs):
    """[2, -3, 5] -> 'f(x) = 2x² − 3x + 5' (highest power first)."""
    n = len(coeffs)
    out = ""
    for idx, c in enumerate(coeffs):
        if abs(c) < EPS:
            continue
        power = n - 1 - idx
        mag = fmt(abs(c))
        first = not out
        if power == 0:
            body = mag                       # constant term, e.g. 5 or 31/9
        else:
            if "/" in mag:                   # fraction: (22/9)x, never 22/9x
                coef = "(" + ("−" if c < 0 and first else "") + mag + ")"
            else:
                coef = "" if mag == "1" else mag
            exp = "" if power == 1 else str(power).translate(SUP)
            body = f"{coef}x{exp}"
        if first:
            if c < 0 and not (power > 0 and "/" in mag):
                body = "−" + body            # sign already inside the brackets otherwise
            out = body
        else:
            out += f" {'−' if c < 0 else '+'} {body}"
    return "f(x) = " + out


def line(title):
    print("\n" + "=" * 8 + f" {title} " + "=" * 8)


def read_numbers(prompt, default):
    """Ask for numbers separated by spaces/commas. Enter = use the default.
    Accepts integers, decimals and fractions like 1/2."""
    while True:
        raw = input(prompt).strip()
        if not raw:
            return list(default)
        try:
            return [float(Fraction(t)) for t in raw.replace(",", " ").split()]
        except (ValueError, ZeroDivisionError):
            print("  ✗ Numbers only, please (example: 1 2 3  or  0.5 1/2 3).")


def read_points(default_xs, default_ys):
    """Keep asking until we get matching x and y lists (at least 2 points)."""
    while True:
        xs = read_numbers("Enter the x-values (Enter = 1 2 3): ", default_xs)
        ys = read_numbers("Enter the y-values (Enter = 4 7 14): ", default_ys)
        if len(xs) != len(ys):
            print(f"  ✗ You gave {len(xs)} x-values but {len(ys)} y-values. Try again.\n")
        elif len(xs) < 2:
            print("  ✗ Need at least 2 points. Try again.\n")
        else:
            return xs, ys


def names_for(n):
    """a, b, c for a quadratic; a₂, a₁, a₀ ... for other sizes."""
    if n == 3:
        return ["a", "b", "c"]
    return [f"a{str(n - 1 - i).translate(SUB)}" for i in range(n)]


def singular_report(A):
    n = A.shape[0]
    show_matrix(A, title="A =")
    print("\ndeterminant() :", fmt(determinant(A)))
    print("rank()        :", rank(A), f"(less than {n})")
    print("NumPy rank    :", np.linalg.matrix_rank(A),
          "| rank matches:", rank(A) == np.linalg.matrix_rank(A))
    try:
        inverse(A)
    except ValueError as e:
        print("inverse()     →", e)
    print("\nMeaning: one x can't have two different y's.")


if __name__ == "__main__":
    print("POLYNOMIAL INTERPOLATION - finding the missing equation")
    print("Press Enter on both questions to use our group's shared system.\n")
    xs, ys = read_points([1, 2, 3], [4, 7, 14])
    n = len(xs)
    A = build_A(xs)
    B = np.array(ys, dtype=float)
    names = names_for(n)

    line(f"1. {n} points → A X = B")
    print("points:", ", ".join(f"({fmt(x)}, {fmt(y)})" for x, y in zip(xs, ys)))
    show_matrix(A, title="\nA =")
    print("\nB = [" + ", ".join(fmt(y) for y in ys) + "]", "   X =", f"[{', '.join(names)}]")

    if rank(A) < n:
        # the user's own points are singular (repeated x)
        line("Singular case: repeated x-value")
        print("Two points share the same x, so no single polynomial fits.\n")
        singular_report(A)
        sys.exit()

    line("2. Determinant: our function vs NumPy")
    print("determinant() :", fmt(determinant(A)))
    print("NumPy         :", fmt(np.linalg.det(A)))
    print("det ≠ 0, so exactly one polynomial passes through the points.")

    line("3. RREF of [A | B], every row operation")
    aug = np.hstack([A, B.reshape(-1, 1)])
    show_matrix(aug, aug=1, title="start:")
    print()
    R = rref(aug, verbose=True)
    show_matrix(R, aug=1, title="\nRREF:")

    # NumPy has no rref(), so we check it two ways:
    # (a) the left block of the RREF must be the identity matrix
    # (b) the last column must equal NumPy's solution of A X = B
    print("\nNumPy check for rref:")
    print("  left block is the identity    :", np.allclose(R[:, :n], np.eye(n)))
    print("  last column = np.linalg.solve :",
          np.allclose(R[:, n], np.linalg.solve(A, B)))

    line("4. Inverse: our function vs NumPy")
    Ainv = inverse(A)
    show_matrix(Ainv, title="A⁻¹ =")
    print("\nmatches NumPy:", np.allclose(Ainv, np.linalg.inv(A)))

    line("5. X = A⁻¹B → reveal the missing equation")
    coeffs = interpolate(xs, ys)
    for name, c in zip(names, coeffs):
        print(f"{name} = {fmt(c)}")
    print("\n" + show_poly(coeffs))
    print("passes through all points:",
          all(np.isclose(sum(c * x ** (n - 1 - i) for i, c in enumerate(coeffs)), y)
              for x, y in zip(xs, ys)))
    print("matches np.linalg.solve  :", np.allclose(coeffs, np.linalg.solve(A, B)))

    # ---- Singular demo: repeat the first x-value ----
    line("6. Singular case: repeated x-value")
    bad_xs = [xs[0], xs[0]] + xs[2:]
    singular_report(build_A(bad_xs))