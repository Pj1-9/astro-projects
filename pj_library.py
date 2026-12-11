# pj_Library.py
# Name: Prajwal Pravin Sahare

import math
import matplotlib.pyplot as plt


# Custom complex number class supporting basic arithmetic and dunder methods
class MyComplex:
    def __init__(self, real=0.0, imag=0.0):
        # Store real and imaginary parts as floats
        self.r = float(real)
        self.i = float(imag)

    # Add a scalar or another MyComplex instance
    def __add__(self, other):
        if isinstance(other, (int, float)):
            return MyComplex(self.r + other, self.i)
        return MyComplex(self.r + other.r, self.i + other.i)

    # Support addition when a scalar or other object is on the left
    def __radd__(self, other):
        return self.__add__(other)

    # Subtract a scalar or another MyComplex instance
    def __sub__(self, other):
        if isinstance(other, (int, float)):
            return MyComplex(self.r - other, self.i)
        return MyComplex(self.r - other.r, self.i - other.i)

    # Support subtraction when a scalar or other object is on the left
    def __rsub__(self, other):
        if isinstance(other, (int, float)):
            return MyComplex(other - self.r, -self.i)
        return MyComplex(other.r - self.r, other.i - self.i)

    # Multiply by a scalar or another MyComplex instance
    def __mul__(self, other):
        if isinstance(other, (int, float)):
            return MyComplex(self.r * other, self.i * other)
        # Compute (a + bi)(c + di) = (ac - bd) + (ad + bc)i
        real = self.r * other.r - self.i * other.i
        imag = self.r * other.i + self.i * other.r
        return MyComplex(real, imag)

    # Support multiplication when a scalar or other object is on the left
    def __rmul__(self, other):
        return self.__mul__(other)

    # Divide by a scalar or another MyComplex instance
    def __truediv__(self, other):
        if isinstance(other, (int, float)):
            return MyComplex(self.r / other, self.i / other)
        denom = other.r**2 + other.i**2
        if denom == 0.0:
            raise ZeroDivisionError("Complex division by zero.")
        real = (self.r * other.r + self.i * other.i) / denom
        imag = (self.i * other.r - self.r * other.i) / denom
        return MyComplex(real, imag)

    # Return the Euclidean modulus sqrt(r^2 + i^2)
    def __abs__(self):
        return math.hypot(self.r, self.i)

    # Return the complex conjugate a - bi
    def conjugate(self):
        return MyComplex(self.r, -self.i)

    # Return an unambiguous developer representation
    def __repr__(self):
        sign = "+" if self.i >= 0 else "-"
        return f"MyComplex({self.r}, {self.i})"

    # Return a readable string representation in a + bi form
    def __str__(self):
        sign = "+" if self.i >= 0 else "-"
        return f"{self.r} {sign} {abs(self.i)}i"


# Generate N uniform random numbers in [0, 1) using a Linear Congruential Generator
def pj_LCG(x_i, a, c, m, N):
    random_numbers_lcg = []
    for _ in range(N):
        # Advance the LCG recurrence relation
        x_i = (a * x_i + c) % m
        random_numbers_lcg.append(x_i / m)
    return random_numbers_lcg


# Plot lagged pairs (x_i, x_{i+p}) to inspect serial correlation in LCG output
def plot_correlation_pj_lcg(random_numbers_lcg, p):
    x_i = random_numbers_lcg[:-p]
    x_i_plus_p = random_numbers_lcg[p:]

    plt.scatter(x_i, x_i_plus_p)
    plt.xlabel('x_i')
    plt.ylabel('x_i+' + str(p))
    plt.title('Correlation between x_i and x_i+' + str(p))
    plt.show()


# Stateful LCG random number generator scaled to [low, high)
def myrand(low=0, high=1, seed=None):
    # Initialize persistent seed state on the first call
    if not hasattr(myrand, "x0"):
        myrand.x0 = 0
    # Reset seed if explicitly supplied
    if seed is not None:
        myrand.x0 = seed
    # Standard parameters (ANSI C / glibc style constants)
    a = 1103515245
    c = 12345
    m = 2**31
    x1 = (a * myrand.x0 + c) % m
    myrand.x0 = x1
    # Normalize to [0.0, 1.0)
    rn = x1 / m
    return low + (high - low) * rn


# Solve linear system Ax = b via Gauss-Jordan elimination with partial pivoting
def gje_16(A, B):
    aug_matrix = []
    n = len(A)

    # Build augmented matrix [A | b]
    for i in range(n):
        aug_matrix.append(A[i] + [B[i]])

    for i in range(n):
        # Find row with largest absolute pivot in column i
        max_row = i
        for j in range(i + 1, n):
            if abs(aug_matrix[j][i]) > abs(aug_matrix[max_row][i]):
                max_row = j
        # Swap current row with pivot row
        aug_matrix[i], aug_matrix[max_row] = aug_matrix[max_row], aug_matrix[i]

        # Normalize pivot row so leading entry becomes 1
        pivot = aug_matrix[i][i]
        for j in range(i, n + 1):
            aug_matrix[i][j] /= pivot

        # Eliminate column i in all other rows
        for k in range(n):
            if k != i:
                factor = aug_matrix[k][i]
                for j in range(i, n + 1):
                    aug_matrix[k][j] -= factor * aug_matrix[i][j]

    solution = [aug_matrix[row][n] for row in range(n)]
    return solution


# Perform in-place Doolittle LU decomposition of square matrix A
def LU_doolittle(A):
    for i in range(len(A)):
        # Compute upper-triangular row entries U[i, j]
        for j in range(i, len(A)):
            A[i][j] -= sum(A[i][k] * A[k][j] for k in range(i))

        # Compute lower-triangular column entries L[j, i] below the diagonal
        for j in range(i + 1, len(A)):
            A[j][i] = (A[j][i] - sum(A[j][k] * A[k][i] for k in range(i))) / A[i][i]

    return A


# Verify symmetry and positive-definiteness, then compute Cholesky factor in place
def ch_decomp(A):
    # Check matrix symmetry
    for i in range(len(A)):
        for j in range(len(A)):
            if A[i][j] != A[j][i]:
                raise ValueError("Matrix is not symmetric")

    # Compute lower-triangular Cholesky factor L such that A = L L^T
    for i in range(len(A)):
        for j in range(i + 1):
            sum_ = sum(A[i][k] * A[j][k] for k in range(j))
            if i == j:
                val = A[i][i] - sum_
                if val <= 1e-12:
                    raise ValueError("Matrix is not positive-definite")
                A[i][j] = val**0.5
            else:
                A[i][j] = (A[i][j] - sum_) / A[j][j]
        # Zero out strictly upper-triangular entries
        for j in range(i + 1, len(A)):
            A[i][j] = 0.0
    return A


# Solve a factored linear system using forward and backward substitution
def for_back_sub(LU, b, method="choleskey"):
    n = len(LU)
    y = [0] * n
    x = [0] * n

    # Forward substitution to solve Ly = b
    for i in range(n):
        sum_l = sum(LU[i][j] * y[j] for j in range(i))
        if method.upper() == "LU":
            y[i] = b[i] - sum_l
        else:
            y[i] = (b[i] - sum_l) / LU[i][i]

    # Backward substitution to solve Ux = y (or L^T x = y for Cholesky)
    for i in range(n - 1, -1, -1):
        if method.upper() == "LU":
            sum_u = sum(LU[i][j] * x[j] for j in range(i + 1, n))
        else:
            sum_u = sum(LU[j][i] * x[j] for j in range(i + 1, n))
        val = (y[i] - sum_u) / LU[i][i]
        # Clamp near-zero numerical noise to exact zero
        x[i] = 0.0 if abs(val) < 1e-12 else val
    return x


# Solve Ax = b iteratively using the Jacobi method with row swapping for zero diagonals
def jacobi_pj(A, b, tol=1e-6, max_iterations=500):
    n = len(A)

    # Ensure non-zero diagonal entries where possible
    for i in range(n):
        if A[i][i] == 0:
            for j in range(i + 1, n):
                if A[j][i] != 0:
                    A[i], A[j] = A[j], A[i]
                    b[i], b[j] = b[j], b[i]
                break
        else:
            continue

    # Start from zero initial guess
    x = [0] * n
    for k in range(max_iterations):
        x_new = [0] * n
        for i in range(n):
            sum_ax = sum(A[i][j] * x[j] for j in range(n) if j != i)
            x_new[i] = (b[i] - sum_ax) / A[i][i]
        # Stop when maximum component change is below tolerance
        if max(abs(x_new[i] - x[i]) for i in range(n)) < tol:
            return x_new, k + 1
        x = x_new
    return x, max_iterations


# Solve Ax = b iteratively using Gauss-Seidel with optional SOR relaxation omega
def gauss_seidel_pj(A, b, tol=1e-6, max_iterations=500, omega=1.0):
    n = len(A)
    # Initial guess
    x = [0] * n

    for k in range(max_iterations):
        x_new = x.copy()
        for i in range(n):
            # Use updated values for indices < i and previous values for indices > i
            sum1 = sum(A[i][j] * x_new[j] for j in range(i))
            sum2 = sum(A[i][j] * x[j] for j in range(i + 1, n))
            x_new[i] = (1 - omega) * x[i] + omega * (b[i] - sum1 - sum2) / A[i][i]
        if max(abs(x_new[i] - x[i]) for i in range(n)) < tol:
            return x_new, k + 1
        x = x_new.copy()
    return x, max_iterations


# Find a root of func(x) = 0 on [a, b] using the bisection method
def bisection_pj(func, a, b, tol=1e-6, max_iterations=100):
    # Expand bracket if endpoints do not bracket a sign change
    while func(a) * func(b) >= 0:
        if abs(func(a)) < abs(func(b)):
            a = a - (b - a) / 3
        else:
            b = b + (b - a) / 3

    for iteration in range(max_iterations):
        c = (a + b) / 2
        if abs(func(c)) < tol or (b - a) / 2 < tol:
            return c, iteration + 1

        # Keep the subinterval containing the sign change
        if func(c) * func(a) < 0:
            b = c
        else:
            a = c
    return (a + b) / 2, max_iterations


# Find a root of func(x) = 0 using the Regula Falsi (false position) method
def regula_falsi_pj(func, a, b, tol=1e-6, max_iterations=100):
    # Expand interval until a sign change is bracketed
    while func(a) * func(b) >= 0:
        if abs(func(a)) < abs(func(b)):
            a = a - (b - a) / 3
        else:
            b = b + (b - a) / 3
    interval = (a, b)

    for iteration in range(max_iterations):
        # Compute secant intersection with the x-axis
        c = (a * func(b) - b * func(a)) / (func(b) - func(a))
        if abs(func(c)) < tol or abs(b - a) < tol:
            return c, iteration + 1, interval

        if func(c) * func(a) < 0:
            b = c
        else:
            a = c
    return (a * func(b) - b * func(a)) / (func(b) - func(a)), max_iterations, interval


# Find a root of func(x) = 0 using Newton-Raphson iterations
def newton_raphson_pj(func, d_func, x0, tol=1e-6, max_iterations=100):
    x = x0
    for iteration in range(max_iterations):
        f_x = func(x)
        df_x = d_func(x)
        x_new = x - f_x / df_x
        if abs(x_new - x) < tol:
            return x_new, iteration + 1
        x = x_new
    return x, max_iterations


# Solve x = func(x) via fixed-point iteration
def fixed_point_pj(func, x0, tol=1e-6, max_iterations=100):
    x = x0
    for iteration in range(max_iterations):
        x_new = func(x)
        if abs(x_new - x) < tol:
            return x_new, iteration + 1
        x = x_new
    return x, max_iterations


# Evaluate a polynomial from highest-degree to lowest-degree coefficients
def polynomial_pj(coeffs, x):
    n = len(coeffs) - 1
    return sum(c * (x ** (n - i)) for i, c in enumerate(coeffs))


# Evaluate the first derivative of a polynomial at x
def d_polynomial_pj(coeffs, x):
    n = len(coeffs) - 1
    return sum(c * (n - i) * (x ** (n - i - 1)) for i, c in enumerate(coeffs) if (n - i) > 0)


# Evaluate the second derivative of a polynomial at x
def d2_polynomial_pj(coeffs, x):
    n = len(coeffs) - 1
    return sum(c * (n - i) * (n - i - 1) * (x ** (n - i - 2)) for i, c in enumerate(coeffs) if (n - i) > 1)


# Find a polynomial root using Laguerre's method
def laguerre(coeffs, guess=0.0, epsilon=1e-7, max_iter=100):
    n = len(coeffs) - 1
    x = guess

    for _ in range(max_iter):
        f_x = polynomial_pj(coeffs, x)
        if abs(f_x) < epsilon:
            return x

        f_prime_x = d_polynomial_pj(coeffs, x)
        f_double_prime_x = d2_polynomial_pj(coeffs, x)

        # Compute Laguerre step using the larger-magnitude denominator
        G = f_prime_x / f_x
        H = G * G - f_double_prime_x / f_x
        denom1 = G + (((n - 1) * (n * H - G * G)) ** 0.5)
        denom2 = G - (((n - 1) * (n * H - G * G)) ** 0.5)

        if abs(denom1) > abs(denom2):
            a_n = n / denom1
        else:
            a_n = n / denom2

        x -= a_n

    return x, max_iter


# Deflate a polynomial by dividing out (x - root) via synthetic division
def deflate(coeffs, root):
    new_coeffs = [coeffs[0]]
    for i in range(1, len(coeffs) - 1):
        new_coeffs.append(coeffs[i] + root * new_coeffs[-1])
    return new_coeffs


# Integrate func over [a, b] with n subintervals using the midpoint rule
def midpoint_pj(func, a, b, n):
    h = (b - a) / n
    total = 0.0
    for i in range(1, n + 1):
        mid = ((a + (i - 1) * h) + (a + i * h)) / 2
        total += func(mid)
    return total * h


# Integrate func over [a, b] with n subintervals using the trapezoidal rule
def trapezoidal_pj(func, a, b, n):
    h = (b - a) / n
    total = 0.5 * (func(a) + func(b))
    for i in range(1, n):
        total += func(a + i * h)
    return total * h


# Integrate func over [a, b] with n subintervals using Simpson's 1/3 rule
def simpson_pj(func, a, b, n):
    h = (b - a) / n
    total = func(a) + func(b)
    for i in range(1, n):
        x_i = a + i * h
        # Alternate weights 2 for even interior nodes and 4 for odd interior nodes
        if i % 2 == 0:
            total += 2 * func(x_i)
        else:
            total += 4 * func(x_i)
    return total * h / 3


# Estimate integral over [a, b] and standard error using Monte Carlo sampling
def monte_carlo_pj(func, a, b, n, seed=None):
    sum_f = 0.0
    sum_f_sq = 0.0
    for i in range(n):
        # Pass seed only on the first draw so subsequent calls advance the stream
        s = seed if i == 0 else None
        x_i = myrand(a, b, seed=s)
        f_x = func(x_i)
        sum_f += f_x
        sum_f_sq += f_x**2
    mean_f = (sum_f * (b - a)) / n
    sigma_f_sq = (sum_f_sq / n) - (sum_f / n) ** 2
    return mean_f, (sigma_f_sq) ** 0.5


# Return Gauss-Laguerre quadrature nodes and weights for N = 1..6
def gauss_laguerre_nodes_weights(N):
    if N == 1:
        return [1.0], [1.0]
    elif N == 2:
        return [0.585786438, 3.414213562], [0.8535, 0.1464]
    elif N == 3:
        return [0.41577456, 2.294280360, 6.289945082], [0.7111, 0.2785, 0.0104]
    elif N == 4:
        return [0.322547689, 1.745761101, 4.536620297, 9.395070912], [0.6032, 0.3574, 0.0389, 0.0005]
    elif N == 5:
        return [0.263560320, 1.413403059, 3.596425771, 7.085810006, 12.640800844], [0.5217, 0.3987, 0.0759, 0.0036, 0.00002]
    elif N == 6:
        return [0.222846604, 1.188932102, 2.992736326, 5.775143569, 9.837467418, 15.982873981], [0.4590, 0.4170, 0.1134, 0.0104, 0.0003, 0.000002]
    else:
        raise ValueError("N must be between 1 and 6")


# Return Gauss-Legendre quadrature nodes and weights for N = 1..6
def gauss_legendre_nodes_weights(N):
    if N == 1:
        return [0.0], [2.0]
    elif N == 2:
        return [-0.577350269, 0.577350269], [1.0, 1.0]
    elif N == 3:
        return [-0.774596669, 0.0, 0.774596669], [0.5556, 0.8889, 0.5556]
    elif N == 4:
        return [-0.861136312, -0.339981044, 0.339981044, 0.861136312], [0.3478, 0.6521, 0.6521, 0.3478]
    elif N == 5:
        return [-0.906179846, -0.538469310, 0.0, 0.538469310, 0.906179846], [0.236, 0.4786, 0.5689, 0.4786, 0.2369]
    elif N == 6:
        return [-0.932469514, -0.661209386, -0.238619186, 0.238619186, 0.661209386, 0.932469514], [0.1713, 0.3608, 0.4679, 0.4679, 0.3608, 0.1713]
    else:
        raise ValueError("N must be between 1 and 6")


# Integrate using Gauss-Legendre on [a, b] or Gauss-Laguerre on [0, inf)
def gauss_quadrature_pj(func, a=None, b=None, N=None, quadrature="gauss_legendre"):
    if quadrature == "gauss_legendre":
        nodes, weights = gauss_legendre_nodes_weights(N)
        integral = 0.0
        for i in range(N):
            # Map node from [-1, 1] to [a, b]
            x_i = 0.5 * (b - a) * nodes[i] + 0.5 * (b + a)
            integral += 0.5 * (b - a) * weights[i] * func(x_i)
        return integral
    elif quadrature == "gauss_laguerre":
        nodes, weights = gauss_laguerre_nodes_weights(N)
        integral = 0.0
        for i in range(N):
            integral += weights[i] * func(nodes[i])
        return integral


# Integrate dy/dt = f(t, y) from t0 to t_end with step size h using classical RK4
def rk4_pj(f, t0, y0, t_end, h):
    t_values = [t0]
    y_values = [y0]

    t = t0
    y = y0

    while t < t_end:
        # Compute four RK4 slopes across the step
        k1 = h * f(t, y)
        k2 = h * f(t + h / 2, y + k1 / 2)
        k3 = h * f(t + h / 2, y + k2 / 2)
        k4 = h * f(t + h, y + k3)

        y += (k1 + 2 * k2 + 2 * k3 + k4) / 6
        t += h

        t_values.append(t)
        y_values.append(y)

    return t_values, y_values


# Approximate dominant eigenvalue and eigenvector using power iteration
def power_iteration_pj(A, num_iterations=1000, tol=1e-6, b_init=None):
    if len(A) != len(A[0]):
        raise ValueError("Matrix must be square")

    n = len(A)
    if b_init is not None:
        b_k = list(b_init)
    else:
        b_k = [float(i + 1) for i in range(n)]

    iterations_taken = 0

    for iteration in range(1, num_iterations + 1):
        iterations_taken = iteration

        # Matrix-vector product A * b_k
        b_k1 = [0.0] * n
        for i in range(n):
            for j in range(n):
                b_k1[i] += A[i][j] * b_k[j]

        # Normalize vector to unit Euclidean length
        norm_b_k1 = math.sqrt(sum(x**2 for x in b_k1))
        if norm_b_k1 == 0:
            break
        b_k1 = [x / norm_b_k1 for x in b_k1]

        # Check convergence up to sign since eigenvectors can flip sign
        diff_pos = all(abs(b_k1[i] - b_k[i]) < tol for i in range(n))
        diff_neg = all(abs(b_k1[i] + b_k[i]) < tol for i in range(n))
        if diff_pos or diff_neg:
            b_k = b_k1
            break

        b_k = b_k1

    # Estimate dominant eigenvalue via Rayleigh quotient b^T A b
    eigenvalue = sum(b_k[i] * sum(A[i][j] * b_k[j] for j in range(n)) for i in range(n))
    return eigenvalue, b_k, iterations_taken


# Evaluate Lagrange interpolating polynomial at x given data points (x_values, y_values)
def lagrange_interpolation_pj(x_values, y_values, x):
    n = len(x_values) - 1
    result = 0.0
    for i in range(n):
        term = y_values[i]
        for j in range(n):
            if j != i:
                term *= (x - x_values[j]) / (x_values[i] - x_values[j])
        result += term
    return result


# Fit a weighted straight line y = a1 + a2*x and return parameter variances and r^2
def least_squares_fit_pj(x_values, y_values, sigma_values=None):
    n = len(x_values)
    if n != len(y_values):
        raise ValueError("x_values and y_values must have the same length")
    if sigma_values is None:
        sigma_values = [1.0] * n
    # Inverse-variance weights w_i = 1 / sigma_i^2
    error = [1.0 / (sigma**2) for sigma in sigma_values]
    sum_error = sum(error)
    sum_x = sum(x * i for x, i in zip(x_values, error))
    sum_y = sum(y * i for y, i in zip(y_values, error))
    sum_xy = sum(x * y * i for x, y, i in zip(x_values, y_values, error))
    sum_xx = sum((x**2) * i for x, i in zip(x_values, error))
    sum_yy = sum((y**2) * i for y, i in zip(y_values, error))

    denominator = sum_error * sum_xx - sum_x**2
    if denominator == 0:
        raise ValueError("Denominator in slope calculation is zero")

    # Solve normal equations for intercept a1 and slope a2
    a2 = (sum_error * sum_xy - sum_x * sum_y) / denominator
    a1 = (sum_xx * sum_y - sum_x * sum_xy) / denominator

    # Parameter variances from inverse normal matrix diagonal
    sigma2_a1 = sum_xx / denominator
    sigma2_a2 = sum_error / denominator

    r_numerator = sum_xy**2
    r_denominator = sum_xx * sum_yy
    if r_denominator == 0:
        raise ValueError("Denominator in correlation coefficient calculation is zero")

    r = r_numerator / r_denominator

    return a1, a2, sigma2_a1, sigma2_a2, r


# Fit a polynomial of given order by solving normal equations via Gauss-Jordan elimination
def least_squares_fit_poly_pj(x_values, y_values, order):
    n_data = len(x_values)
    if n_data != len(y_values):
        raise ValueError("x_values and y_values must have the same length")

    # Assemble Vandermonde/Hankel normal matrix of power sums
    hankel_matrix = [
        [sum(x ** (i + j) for x in x_values) for j in range(order + 1)]
        for i in range(order + 1)
    ]

    rhs = [sum(y * (x**i) for x, y in zip(x_values, y_values)) for i in range(order + 1)]
    return gje_16(hankel_matrix, rhs)


# Fit data using a custom list of basis functions up to `order`
def poly_modcheb_pj(x_values, y_values, basis, order):
    n_data = len(x_values)
    if n_data != len(y_values):
        raise ValueError("x_values and y_values must have the same length")

    num_params = order + 1
    selected_basis = basis[:num_params]

    # Build Gram matrix M_jk = sum_i phi_j(x_i) * phi_k(x_i)
    M = [
        [sum(phi_j(x) * phi_k(x) for x in x_values) for phi_k in selected_basis]
        for phi_j in selected_basis
    ]

    rhs = [sum(y * phi_j(x) for x, y in zip(x_values, y_values)) for phi_j in selected_basis]
    return gje_16(M, rhs)


# Fit a Chebyshev polynomial expansion of given order over [min(x), max(x)]
def poly_cheb_pj(x_values, y_values, order):
    n_data = len(x_values)
    if n_data != len(y_values):
        raise ValueError("x_values and y_values must have the same length")

    a = min(x_values)
    b = max(x_values)
    # Map x from [a, b] onto the standard Chebyshev interval [-1, 1]
    x_scaled = [(2 * (x - a) / (b - a)) - 1 for x in x_values]

    # Evaluate Chebyshev polynomials T_0..T_order via three-term recurrence
    t_evals = []
    for xt in x_scaled:
        row_t = []
        for deg in range(order + 1):
            if deg == 0:
                row_t.append(1.0)
            elif deg == 1:
                row_t.append(float(xt))
            else:
                t_prev2 = 1.0
                t_prev1 = float(xt)
                for _ in range(2, deg + 1):
                    t_curr = 2.0 * xt * t_prev1 - t_prev2
                    t_prev2 = t_prev1
                    t_prev1 = t_curr
                row_t.append(t_prev1)
        t_evals.append(row_t)

    M = [
        [sum((t_evals[i][j]) * (t_evals[i][k]) for i in range(n_data)) for k in range(order + 1)]
        for j in range(order + 1)
    ]

    rhs = [sum(y * t_evals[i][j] for i, y in enumerate(y_values)) for j in range(order + 1)]

    coefficients = gje_16(M, rhs)

    return coefficients, x_scaled


# Evaluate a Chebyshev series with given coefficients at x using [x_min, x_max] scaling
def cheb_eval(coeffs, x, x_min, x_max):
    xt = (2.0 * (x - x_min) / (x_max - x_min)) - 1.0
    t_vals = [1.0, xt]
    for k in range(2, len(coeffs)):
        t_vals.append(2.0 * xt * t_vals[-1] - t_vals[-2])
    return sum(c * t for c, t in zip(coeffs, t_vals))


# Convert mass, length, time, or velocity between physical units and G = 1 code units
def convert_astro_units(value, from_unit, to_unit):
    # Physical constants in SI units
    g_si = 6.67430e-11
    m_sun_kg = 1.98847e30
    au_m = 1.495978707e11

    # Characteristic time scale T0 (s) and velocity scale V0 (km/s) for G = 1
    t0_s = math.sqrt((au_m ** 3) / (g_si * m_sun_kg))
    v0_kms = (au_m / t0_s) / 1000.0

    # Convert mass between kg, g, and solar masses
    if from_unit in ("kg", "g", "m_sun") and to_unit in ("kg", "g", "m_sun"):
        # Normalize input mass to kilograms
        if from_unit == "kg":
            mass_kg = value
        elif from_unit == "g":
            mass_kg = value / 1000.0
        elif from_unit == "m_sun":
            mass_kg = value * m_sun_kg

        # Convert kilograms to target mass unit
        if to_unit == "kg":
            return mass_kg
        elif to_unit == "g":
            return mass_kg * 1000.0
        elif to_unit == "m_sun":
            return mass_kg / m_sun_kg

    # Convert length between m, km, cm, and AU
    if from_unit in ("m", "km", "cm", "au") and to_unit in ("m", "km", "cm", "au"):
        # Normalize input length to meters
        if from_unit == "m":
            length_m = value
        elif from_unit == "km":
            length_m = value * 1000.0
        elif from_unit == "cm":
            length_m = value / 100.0
        elif from_unit == "au":
            length_m = value * au_m

        # Convert meters to target length unit
        if to_unit == "m":
            return length_m
        elif to_unit == "km":
            return length_m / 1000.0
        elif to_unit == "cm":
            return length_m * 100.0
        elif to_unit == "au":
            return length_m / au_m

    # Convert time between seconds, years, and G = 1 code time units (T0)
    if from_unit in ("s", "yr", "code_t") and to_unit in ("s", "yr", "code_t"):
        # Normalize input time to seconds
        if from_unit == "s":
            time_s = value
        elif from_unit == "yr":
            time_s = value * (2.0 * math.pi * t0_s)
        elif from_unit == "code_t":
            time_s = value * t0_s

        # Convert seconds to target time unit
        if to_unit == "s":
            return time_s
        elif to_unit == "yr":
            return time_s / (2.0 * math.pi * t0_s)
        elif to_unit == "code_t":
            return time_s / t0_s

    # Convert velocity between m/s, km/s, AU/yr, and G = 1 code velocity units (AU / T0)
    if from_unit in ("m_s", "km_s", "au_yr", "code_v") and to_unit in ("m_s", "km_s", "au_yr", "code_v"):
        # Normalize input velocity to km/s
        if from_unit == "km_s":
            vel_kms = value
        elif from_unit == "m_s":
            vel_kms = value / 1000.0
        elif from_unit == "au_yr":
            vel_kms = value * (au_m / 1000.0) / (2.0 * math.pi * t0_s)
        elif from_unit == "code_v":
            vel_kms = value * v0_kms

        # Convert km/s to target velocity unit
        if to_unit == "km_s":
            return vel_kms
        elif to_unit == "m_s":
            return vel_kms * 1000.0
        elif to_unit == "au_yr":
            return vel_kms * (2.0 * math.pi * t0_s) / (au_m / 1000.0)
        elif to_unit == "code_v":
            return vel_kms / v0_kms

    raise ValueError("Incompatible or unsupported units")
