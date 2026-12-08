import numpy as np
import matplotlib.pyplot as plt

from scipy.integrate import trapezoid
from scipy.optimize import bisect
from scipy.special import eval_laguerre

# Ускорение метода Нумерова при наличии Numba

try:
    from numba import njit
except ImportError:
    def njit(function):
        return function


# Параметры индивидуального задания

POTENTIAL_NUMBER = 16
N_EXCITED = 2

C_LENGTH = 0.5292
C_ENERGY = 27.212

L = 3.0 / C_LENGTH
V0 = 25.0 / C_ENERGY
W = 4.0

# Параметры гауссова возмущения из примера лабораторной №2

A = 0.01
D = 0.5

# Параметры численного расчёта

N = 6001

NUMBER_OF_STATES = 18
KMAX = 18

EPS = 1e-12
ENERGY_STEP = 0.002

X = np.linspace(-L, L, N)

H = X[1] - X[0]
C = H ** 2 / 12.0

R = N // 2


# Невозмущённый потенциал варианта 16

def potential(x):
    x = np.asarray(x, dtype=float)

    return np.where(
        np.abs(x) < L,
        V0 * eval_laguerre(5, np.abs(x)),
        W
    )


# Возмущение в виде центрального гауссова пика

def perturbation(x):
    x = np.asarray(x, dtype=float)

    return np.where(
        np.abs(x) < L,
        A * np.exp(-x ** 2 / D ** 2),
        0.0
    )


# Полный потенциал возмущённой системы

def full_potential(x):
    return potential(x) + perturbation(x)


U0 = potential(X)
V = perturbation(X)
U = full_potential(X)


# Численное интегрирование методом трапеций

def integrate(y, x=X):
    return trapezoid(y, x=x)


# Метод Нумерова

@njit
def numerov_core(f, n, r):
    psi = np.zeros(n)
    phi = np.zeros(n)

    # Начальные условия на левой границе

    psi[0] = 0.0
    psi[1] = 1e-9

    # Начальные условия на правой границе

    phi[-1] = 0.0
    phi[-2] = 1e-9

    # Интегрирование слева направо

    for i in range(1, r + 2):
        psi[i + 1] = (
            2.0 * (1.0 - 5.0 * f[i]) * psi[i]
            - (1.0 + f[i - 1]) * psi[i - 1]
        ) / (1.0 + f[i + 1])

    # Интегрирование справа налево

    for i in range(n - 2, r - 2, -1):
        phi[i - 1] = (
            2.0 * (1.0 - 5.0 * f[i]) * phi[i]
            - (1.0 + f[i + 1]) * phi[i + 1]
        ) / (1.0 + f[i - 1])

    return psi, phi


def numerov(energy, potential_values):
    q = 2.0 * (energy - potential_values)

    f = C * q

    return numerov_core(f, N, R)


# Пятиузловая формула первой производной

def derivative_at(values, i):
    return (
        values[i - 2]
        - 8.0 * values[i - 1]
        + 8.0 * values[i + 1]
        - values[i + 2]
    ) / (12.0 * H)


# Вычисление производной на всей сетке

def derivative(values):
    result = np.gradient(
        values,
        H,
        edge_order=2
    )

    result[2:-2] = (
        values[:-4]
        - 8.0 * values[1:-3]
        + 8.0 * values[3:-1]
        - values[4:]
    ) / (12.0 * H)

    return result


# Функция согласования решений

def mismatch(energy, potential_values, parity):
    psi, phi = numerov(
        energy,
        potential_values
    )

    psi /= np.max(np.abs(psi))
    phi /= np.max(np.abs(phi))

    if parity == "even":
        # Для чётного состояния производная
        # волновой функции в центре равна нулю

        d_left = derivative_at(psi, R)
        d_right = derivative_at(phi, R)

        return d_left - d_right

    if parity == "odd":
        # Для нечётного состояния волновая
        # функция в центре равна нулю

        return psi[R] + phi[R]

    raise ValueError("Неизвестный тип состояния")


# Нормировка волновой функции

def normalize(psi):
    norm = integrate(np.abs(psi) ** 2)

    if norm <= 0.0 or not np.isfinite(norm):
        raise ValueError("Ошибка нормировки")

    return psi / np.sqrt(norm)


# Сшивка левого и правого решений

def build_wavefunction(
    energy,
    potential_values,
    parity
):
    psi, phi = numerov(
        energy,
        potential_values
    )

    psi /= np.max(np.abs(psi))
    phi /= np.max(np.abs(phi))

    if parity == "even":

        if abs(phi[R]) < EPS:
            raise ValueError("Ошибка сшивки")

        coefficient = psi[R] / phi[R]

    else:

        d_left = derivative_at(psi, R)
        d_right = derivative_at(phi, R)

        if abs(d_right) < EPS:
            raise ValueError("Ошибка сшивки")

        coefficient = d_left / d_right

    phi *= coefficient

    wave = np.zeros(N)

    wave[:R + 1] = psi[:R + 1]
    wave[R + 1:] = phi[R + 1:]

    # Восстановление точной чётности

    if parity == "even":
        wave = 0.5 * (wave + wave[::-1])

    else:
        wave = 0.5 * (wave - wave[::-1])
        wave[R] = 0.0

    # Граничные условия

    wave[0] = 0.0
    wave[-1] = 0.0

    wave = normalize(wave)

    # Согласование знака волновой функции

    if wave[1] < 0:
        wave = -wave

    return wave


# Подсчёт внутренних узлов

def count_nodes(psi):
    values = psi[1:-1]

    threshold = (
        1e-8 * np.max(np.abs(values))
    )

    values = values[
        np.abs(values) > threshold
    ]

    return int(
        np.count_nonzero(
            values[:-1] * values[1:] < 0
        )
    )


# Поиск энергетических уровней заданной чётности

def find_parity_levels(
    potential_values,
    parity,
    required_count
):
    if required_count == 0:
        return []

    levels = []

    # Нижняя граница энергетического спектра

    e_min = float(
        np.min(potential_values[1:-1])
    ) + 1e-6

    # Верхняя оценка энергетического спектра

    max_state_number = 2 * required_count

    e_max = (
        float(np.max(potential_values))
        + (
            (max_state_number + 2) * np.pi
        ) ** 2 / (8.0 * L ** 2)
        + 1.0
    )

    e_left = e_min

    f_left = mismatch(
        e_left,
        potential_values,
        parity
    )

    while e_left < e_max:

        e_right = min(
            e_left + ENERGY_STEP,
            e_max
        )

        f_right = mismatch(
            e_right,
            potential_values,
            parity
        )

        # Проверка смены знака невязки

        if (
            np.isfinite(f_left)
            and np.isfinite(f_right)
            and f_left * f_right <= 0.0
        ):

            energy = bisect(
                lambda e: mismatch(
                    e,
                    potential_values,
                    parity
                ),
                e_left,
                e_right,
                xtol=EPS,
                maxiter=200
            )

            duplicate = any(
                abs(energy - state["energy"]) < 1e-9
                for state in levels
            )

            if not duplicate:

                psi = build_wavefunction(
                    energy,
                    potential_values,
                    parity
                )

                nodes = count_nodes(psi)

                expected_nodes = (
                    2 * len(levels)
                    + (1 if parity == "odd" else 0)
                )

                if nodes != expected_nodes:
                    raise RuntimeError(
                        "Пропущен энергетический уровень. "
                        "Уменьшите ENERGY_STEP."
                    )

                levels.append({
                    "n": nodes,
                    "energy": energy,
                    "psi": psi,
                    "nodes": nodes,
                    "parity": parity
                })

                print(
                    f"Найден уровень: "
                    f"n = {nodes:2d}, "
                    f"E = {energy: .12f} Ха, "
                    f"узлов = {nodes}"
                )

                if len(levels) == required_count:
                    return levels

        e_left = e_right
        f_left = f_right

    raise RuntimeError(
        "Не удалось найти необходимое "
        "количество энергетических уровней"
    )


# Поиск спектра собственных состояний

def find_energy_levels(
    potential_values,
    number_of_states
):
    if number_of_states < 1:
        raise ValueError(
            "Количество состояний должно быть положительным"
        )

    # Основное состояние имеет номер n = 0

    even_count = (
        number_of_states + 1
    ) // 2

    odd_count = number_of_states // 2

    # Раздельный поиск чётных и нечётных состояний
    # необходим из-за близости уровней E0 и E1

    even_levels = find_parity_levels(
        potential_values,
        "even",
        even_count
    )

    odd_levels = find_parity_levels(
        potential_values,
        "odd",
        odd_count
    )

    levels = even_levels + odd_levels

    levels.sort(
        key=lambda state: state["energy"]
    )

    for i, state in enumerate(levels):

        if state["nodes"] != i:
            raise RuntimeError(
                "Нарушена осцилляционная теорема"
            )

        state["n"] = i

    return levels


# Вычисление матричного элемента возмущения

def matrix_element(state_m, state_n):
    psi_m = state_m["psi"]
    psi_n = state_n["psi"]

    return integrate(
        np.conjugate(psi_m) * V * psi_n
    )


# Построение матрицы оператора возмущения

def build_perturbation_matrix(states):
    size = len(states)

    matrix = np.zeros(
        (size, size),
        dtype=float
    )

    for m in range(size):

        for n in range(m, size):

            value = matrix_element(
                states[m],
                states[n]
            ).real

            matrix[m, n] = value
            matrix[n, m] = value

    return matrix


# Поправка первого порядка к энергии

def first_order_energy(matrix):
    return matrix[0, 0]


# Поправка второго порядка к энергии

def second_order_energy(
    states,
    matrix,
    kmax
):
    if not 1 <= kmax <= len(states):
        raise ValueError(
            "Некорректное значение kmax"
        )

    e0 = states[0]["energy"]

    correction = 0.0

    for m in range(1, kmax):

        em = states[m]["energy"]

        denominator = e0 - em

        if abs(denominator) < EPS:
            raise ValueError(
                "Слишком малая разность энергий"
            )

        # Чётное возмущение не смешивает
        # состояния различной чётности

        if states[m]["parity"] != states[0]["parity"]:
            continue

        correction += (
            abs(matrix[m, 0]) ** 2
            / denominator
        )

    return correction


# Поправка первого порядка к волновой функции

def first_order_wavefunction(
    states,
    matrix,
    kmax
):
    e0 = states[0]["energy"]

    correction = np.zeros(N)

    coefficients = np.zeros(kmax)

    for m in range(1, kmax):

        em = states[m]["energy"]

        denominator = e0 - em

        if abs(denominator) < EPS:
            raise ValueError(
                "Слишком малая разность энергий"
            )

        if states[m]["parity"] != states[0]["parity"]:
            continue

        coefficient = (
            matrix[m, 0]
            / denominator
        )

        coefficients[m] = coefficient

        correction += (
            coefficient * states[m]["psi"]
        )

    return correction, coefficients


# Расчёт возмущённого основного состояния

def perturbation_theory(
    states,
    matrix,
    kmax
):
    ground_state = states[0]

    e0 = ground_state["energy"]
    psi0 = ground_state["psi"]

    # Поправка первого порядка к энергии

    e1 = first_order_energy(matrix)

    # Поправка второго порядка к энергии

    e2 = second_order_energy(
        states,
        matrix,
        kmax
    )

    # Полная энергия во втором приближении

    corrected_energy = e0 + e1 + e2

    # Поправка первого порядка к волновой функции

    psi1, coefficients = first_order_wavefunction(
        states,
        matrix,
        kmax
    )

    # Волновая функция в первом приближении

    corrected_psi_raw = psi0 + psi1

    norm_before = integrate(
        np.abs(corrected_psi_raw) ** 2
    )

    corrected_psi = normalize(
        corrected_psi_raw
    )

    norm_after = integrate(
        np.abs(corrected_psi) ** 2
    )

    return {
        "energy_0": e0,
        "energy_1": e1,
        "energy_2": e2,
        "energy_first": e0 + e1,
        "energy_total": corrected_energy,
        "psi_0": psi0,
        "psi_1": psi1,
        "psi": corrected_psi,
        "coefficients": coefficients,
        "norm_before": norm_before,
        "norm_after": norm_after
    }


# Проверка применимости теории возмущений

def check_perturbation_validity(
    states,
    matrix,
    kmax
):
    e0 = states[0]["energy"]

    ratios = np.zeros(kmax)

    max_odd_element = 0.0

    print("\n" + "=" * 76)
    print("ПРОВЕРКА ПРИМЕНИМОСТИ ТЕОРИИ ВОЗМУЩЕНИЙ")
    print("=" * 76)

    print(
        f"{'m':>3}"
        f"{'V_m0, Ха':>23}"
        f"{'E0 - Em, Ха':>23}"
        f"{'Отношение':>23}"
    )

    for m in range(1, kmax):

        difference = (
            e0 - states[m]["energy"]
        )

        value = matrix[m, 0]

        ratio = (
            abs(value)
            / abs(difference)
        )

        ratios[m] = ratio

        if states[m]["parity"] == "odd":

            max_odd_element = max(
                max_odd_element,
                abs(value)
            )

        print(
            f"{m:>3d}"
            f"{value:>23.12e}"
            f"{difference:>23.12e}"
            f"{ratio:>23.12e}"
        )

    max_index = int(
        np.argmax(ratios)
    )

    max_ratio = ratios[max_index]

    print(
        f"\nМаксимальное отношение: "
        f"{max_ratio:.12e}"
    )

    print(
        f"Номер соответствующего состояния: "
        f"m = {max_index}"
    )

    print(
        f"Максимальный матричный элемент "
        f"для нечётных состояний: "
        f"{max_odd_element:.12e} Ха"
    )

    energy_gap = (
        states[1]["energy"]
        - states[0]["energy"]
    )

    print(
        f"\nРасстояние между уровнями E0 и E1: "
        f"{energy_gap:.12e} Ха"
    )

    print(
        f"Расстояние между уровнями E0 и E1: "
        f"{energy_gap * C_ENERGY:.12e} эВ"
    )

    if max_ratio < 0.1:

        print(
            "\nКоэффициенты смешивания малы."
        )

    else:

        print(
            "\nВнимание: условие малости "
            "возмущения требует дополнительной проверки."
        )

    return ratios


# Проверка сходимости поправок

def calculate_convergence(
    states,
    matrix
):
    k_values = np.arange(
        1,
        len(states) + 1
    )

    corrections = []

    energies = []

    e0 = states[0]["energy"]
    e1 = first_order_energy(matrix)

    print("\n" + "=" * 76)
    print("СХОДИМОСТЬ ТЕОРИИ ВОЗМУЩЕНИЙ")
    print("=" * 76)

    print(
        f"{'kmax':>6}"
        f"{'E(2), Ха':>25}"
        f"{'E итоговая, Ха':>25}"
    )

    for k in k_values:

        e2 = second_order_energy(
            states,
            matrix,
            int(k)
        )

        energy = e0 + e1 + e2

        corrections.append(e2)
        energies.append(energy)

        print(
            f"{k:>6d}"
            f"{e2:>25.12e}"
            f"{energy:>25.12f}"
        )

    return {
        "k": k_values,
        "energy_2": np.array(corrections),
        "energy_total": np.array(energies)
    }


# Прямое решение возмущённой задачи
# методом пристрелки

def shooting_ground_state():
    levels = find_energy_levels(
        U,
        1
    )

    return levels[0]


# Согласование знаков волновых функций

def align_wavefunction(psi, reference):
    overlap = integrate(
        np.conjugate(reference) * psi
    )

    if overlap.real < 0:
        return -psi

    return psi.copy()


# Сравнение энергий

def compare_energies(
    perturbation_result,
    shooting_state
):
    energy_pt = (
        perturbation_result["energy_total"]
    )

    energy_shooting = (
        shooting_state["energy"]
    )

    difference = (
        energy_pt - energy_shooting
    )

    absolute_error = abs(difference)

    relative_error = (
        absolute_error
        / abs(energy_shooting)
    )

    shift_pt = (
        energy_pt
        - perturbation_result["energy_0"]
    )

    shift_shooting = (
        energy_shooting
        - perturbation_result["energy_0"]
    )

    if abs(shift_shooting) > EPS:

        shift_relative_error = (
            abs(shift_pt - shift_shooting)
            / abs(shift_shooting)
        )

    else:

        shift_relative_error = np.nan

    return {
        "energy_pt": energy_pt,
        "energy_shooting": energy_shooting,
        "difference": difference,
        "absolute_error": absolute_error,
        "relative_error": relative_error,
        "shift_pt": shift_pt,
        "shift_shooting": shift_shooting,
        "shift_relative_error": shift_relative_error
    }


# Сравнение волновых функций

def compare_wavefunctions(
    psi_pt,
    psi_shooting
):
    psi_shooting = align_wavefunction(
        psi_shooting,
        psi_pt
    )

    difference = psi_pt - psi_shooting

    # Интегральная норма разности

    l2_error = np.sqrt(
        integrate(np.abs(difference) ** 2)
    )

    # Максимальное точечное отклонение

    max_error = np.max(
        np.abs(difference)
    )

    # Коэффициент перекрытия

    overlap = integrate(
        np.conjugate(psi_shooting) * psi_pt
    )

    # Квадрат модуля перекрытия

    fidelity = abs(overlap) ** 2

    rho_pt = np.abs(psi_pt) ** 2

    rho_shooting = (
        np.abs(psi_shooting) ** 2
    )

    density_difference = (
        rho_pt - rho_shooting
    )

    density_l1_error = integrate(
        np.abs(density_difference)
    )

    return {
        "psi_shooting": psi_shooting,
        "difference": difference,
        "l2_error": l2_error,
        "max_error": max_error,
        "overlap": overlap,
        "fidelity": fidelity,
        "density_difference": density_difference,
        "density_l1_error": density_l1_error
    }


# Квантовомеханические средние

def calculate_expectations(
    psi,
    potential_values
):
    rho = np.abs(psi) ** 2

    dpsi = derivative(psi)

    normalization = integrate(rho)

    mean_x = integrate(
        X * rho
    )

    mean_x2 = integrate(
        X ** 2 * rho
    )

    mean_p = integrate(
        np.conjugate(psi) * (-1j * dpsi)
    )

    # Средний квадрат импульса вычисляется
    # через интеграл квадрата первой производной.
    # Формула применима и к приближённой функции.

    mean_p2 = integrate(
        np.abs(dpsi) ** 2
    )

    variance_x = (
        mean_x2 - mean_x ** 2
    )

    variance_p = (
        mean_p2 - abs(mean_p) ** 2
    )

    mean_t = 0.5 * mean_p2

    mean_u = integrate(
        potential_values * rho
    )

    mean_energy = mean_t + mean_u

    uncertainty = np.sqrt(
        max(variance_x, 0.0)
        * max(variance_p, 0.0)
    )

    probability_mask = (
        X >= L / 2.0 - EPS
    )

    probability = integrate(
        rho[probability_mask],
        X[probability_mask]
    )

    return {
        "normalization": normalization,
        "mean_x": mean_x,
        "mean_x2": mean_x2,
        "mean_p": mean_p,
        "mean_p2": mean_p2,
        "variance_x": variance_x,
        "variance_p": variance_p,
        "mean_t": mean_t,
        "mean_u": mean_u,
        "mean_energy": mean_energy,
        "uncertainty": uncertainty,
        "probability": probability
    }


# Проверка ортонормированности базиса

def check_orthogonality(states):
    size = len(states)

    overlap_matrix = np.zeros(
        (size, size)
    )

    for m in range(size):

        for n in range(m, size):

            value = integrate(
                states[m]["psi"]
                * states[n]["psi"]
            )

            overlap_matrix[m, n] = value
            overlap_matrix[n, m] = value

    identity = np.eye(size)

    error_matrix = (
        overlap_matrix - identity
    )

    max_error = np.max(
        np.abs(error_matrix)
    )

    diagonal_error = np.max(
        np.abs(
            np.diag(overlap_matrix) - 1.0
        )
    )

    off_diagonal = (
        overlap_matrix
        - np.diag(
            np.diag(overlap_matrix)
        )
    )

    max_off_diagonal = np.max(
        np.abs(off_diagonal)
    )

    print("\n" + "=" * 76)
    print("ПРОВЕРКА ОРТОНОРМИРОВАННОСТИ БАЗИСА")
    print("=" * 76)

    print(
        f"Максимальное отклонение от единичной матрицы: "
        f"{max_error:.12e}"
    )

    print(
        f"Максимальная погрешность нормировки: "
        f"{diagonal_error:.12e}"
    )

    print(
        f"Максимальное недиагональное перекрытие: "
        f"{max_off_diagonal:.12e}"
    )

    return overlap_matrix


# Вывод спектра невозмущённой системы

def print_energy_levels(states):
    print("\n" + "=" * 76)
    print("СПЕКТР НЕВОЗМУЩЁННОЙ СИСТЕМЫ")
    print("=" * 76)

    print(
        f"{'n':>3}"
        f"{'E, Ха':>22}"
        f"{'E, эВ':>22}"
        f"{'Узлы':>8}"
        f"{'Чётность':>15}"
    )

    for state in states:

        parity_name = (
            "чётная"
            if state["parity"] == "even"
            else "нечётная"
        )

        print(
            f"{state['n']:>3d}"
            f"{state['energy']:>22.12f}"
            f"{state['energy'] * C_ENERGY:>22.9f}"
            f"{state['nodes']:>8d}"
            f"{parity_name:>15}"
        )


# Вывод результатов теории возмущений

def print_perturbation_results(result):
    print("\n" + "=" * 76)
    print("ТЕОРИЯ ВОЗМУЩЕНИЙ")
    print("=" * 76)

    print("\nНевозмущённая энергия:")

    print(
        f"E0(0) = "
        f"{result['energy_0']:.12f} Ха"
    )

    print(
        f"E0(0) = "
        f"{result['energy_0'] * C_ENERGY:.12f} эВ"
    )

    print("\nПоправка первого порядка:")

    print(
        f"E0(1) = "
        f"{result['energy_1']:.12e} Ха"
    )

    print(
        f"E0(1) = "
        f"{result['energy_1'] * C_ENERGY:.12e} эВ"
    )

    print("\nПоправка второго порядка:")

    print(
        f"E0(2) = "
        f"{result['energy_2']:.12e} Ха"
    )

    print(
        f"E0(2) = "
        f"{result['energy_2'] * C_ENERGY:.12e} эВ"
    )

    print("\nЭнергия в первом приближении:")

    print(
        f"E0 = E0(0) + E0(1) = "
        f"{result['energy_first']:.12f} Ха"
    )

    print("\nЭнергия во втором приближении:")

    print(
        f"E0 = E0(0) + E0(1) + E0(2) = "
        f"{result['energy_total']:.12f} Ха"
    )

    print(
        f"E0 = "
        f"{result['energy_total'] * C_ENERGY:.12f} эВ"
    )

    print("\nНормировка волновой функции:")

    print(
        f"До нормировки: "
        f"{result['norm_before']:.12f}"
    )

    print(
        f"После нормировки: "
        f"{result['norm_after']:.12f}"
    )

    print("\nКоэффициенты поправки к волновой функции:")

    for m, coefficient in enumerate(
        result["coefficients"]
    ):

        if m == 0:
            continue

        print(
            f"c[{m:2d}] = "
            f"{coefficient: .12e}"
        )

    correction_norm = np.sqrt(
        integrate(
            np.abs(result["psi_1"]) ** 2
        )
    )

    print(
        f"\nНорма поправки первого порядка: "
        f"{correction_norm:.12e}"
    )


# Вывод результатов сравнения методов

def print_comparison_results(
    energy_comparison,
    wave_comparison,
    shooting_state
):
    print("\n" + "=" * 76)
    print("СРАВНЕНИЕ С МЕТОДОМ ПРИСТРЕЛКИ")
    print("=" * 76)

    print(
        f"Количество узлов прямого решения: "
        f"{shooting_state['nodes']}"
    )

    print("\nЭнергия по теории возмущений:")

    print(
        f"E = "
        f"{energy_comparison['energy_pt']:.12f} Ха"
    )

    print(
        f"E = "
        f"{energy_comparison['energy_pt'] * C_ENERGY:.12f} эВ"
    )

    print("\nЭнергия методом пристрелки:")

    print(
        f"E = "
        f"{energy_comparison['energy_shooting']:.12f} Ха"
    )

    print(
        f"E = "
        f"{energy_comparison['energy_shooting'] * C_ENERGY:.12f} эВ"
    )

    print("\nПогрешность вычисления энергии:")

    print(
        f"Абсолютная разность: "
        f"{energy_comparison['absolute_error']:.12e} Ха"
    )

    print(
        f"Абсолютная разность: "
        f"{energy_comparison['absolute_error'] * C_ENERGY:.12e} эВ"
    )

    print(
        f"Относительная разность: "
        f"{energy_comparison['relative_error'] * 100:.12e} %"
    )

    print("\nИзменение энергии под действием возмущения:")

    print(
        f"Теория возмущений: "
        f"{energy_comparison['shift_pt']:.12e} Ха"
    )

    print(
        f"Метод пристрелки: "
        f"{energy_comparison['shift_shooting']:.12e} Ха"
    )

    print(
        f"Относительная погрешность изменения энергии: "
        f"{energy_comparison['shift_relative_error'] * 100:.12e} %"
    )

    print("\nСравнение волновых функций:")

    print(
        f"L2-норма разности: "
        f"{wave_comparison['l2_error']:.12e}"
    )

    print(
        f"Максимальное точечное различие: "
        f"{wave_comparison['max_error']:.12e}"
    )

    print(
        f"Коэффициент перекрытия: "
        f"{wave_comparison['overlap'].real:.12f}"
    )

    print(
        f"Квадрат модуля перекрытия: "
        f"{wave_comparison['fidelity']:.12f}"
    )

    print(
        f"L1-норма разности плотностей: "
        f"{wave_comparison['density_l1_error']:.12e}"
    )


# Вывод квантовомеханических средних

def print_expectations(
    name,
    result
):
    print("\n" + "=" * 76)
    print(name)
    print("=" * 76)

    print(
        f"Нормировка = "
        f"{result['normalization']:.12f}"
    )

    print(
        f"<x> = "
        f"{result['mean_x']:.12e} а.е."
    )

    print(
        f"<x²> = "
        f"{result['mean_x2']:.12f} а.е.²"
    )

    print(
        f"<x> = "
        f"{result['mean_x'] * C_LENGTH:.12e} Å"
    )

    print(
        f"<x²> = "
        f"{result['mean_x2'] * C_LENGTH ** 2:.12f} Å²"
    )

    print(
        f"<px> = "
        f"{result['mean_p'].real:.12e} "
        f"+ ({result['mean_p'].imag:.12e})i а.е."
    )

    print(
        f"<px²> = "
        f"{result['mean_p2']:.12f} а.е.²"
    )

    print(
        f"<(Δx)²> = "
        f"{result['variance_x']:.12f} а.е.²"
    )

    print(
        f"<(Δpx)²> = "
        f"{result['variance_p']:.12f} а.е.²"
    )

    print(
        f"<T> = "
        f"{result['mean_t']:.12f} Ха"
    )

    print(
        f"<U> = "
        f"{result['mean_u']:.12f} Ха"
    )

    print(
        f"<H> = "
        f"{result['mean_energy']:.12f} Ха"
    )

    print(
        f"Δx * Δpx = "
        f"{result['uncertainty']:.12f}"
    )

    print(
        f"P([L/2, L]) = "
        f"{result['probability']:.12f}"
    )

    print(
        f"P([L/2, L]) = "
        f"{result['probability'] * 100:.9f} %"
    )


# Настройка оформления графиков

def configure_plots():
    plt.style.use("default")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,

        "figure.figsize": (10, 5),
        "figure.facecolor": "#ffffff",

        "axes.facecolor": "#f8fafc",
        "axes.edgecolor": "#94a3b8",
        "axes.labelcolor": "#334155",
        "axes.titlecolor": "#1e293b",

        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,

        "axes.spines.top": False,
        "axes.spines.right": False,

        "grid.color": "#cbd5e1",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "grid.alpha": 0.65,

        "xtick.color": "#475569",
        "ytick.color": "#475569",

        "legend.frameon": False,

        "savefig.dpi": 300,
        "savefig.bbox": "tight",

        "axes.formatter.use_mathtext": True
    })


# Общая настройка координатных осей

def configure_axis(ax):
    ax.grid(True)

    ax.set_xlim(
        -L * C_LENGTH,
        L * C_LENGTH
    )

    ax.set_xlabel(
        "Координата x, Å"
    )

    ax.axhline(
        0,
        color="#64748b",
        linewidth=0.8
    )

    ax.axvline(
        0,
        color="#94a3b8",
        linewidth=0.8,
        linestyle=":"
    )


# График исходного и полного потенциалов

def plot_potentials():
    fig, ax = plt.subplots()

    x_angstrom = X * C_LENGTH

    ax.plot(
        x_angstrom[1:-1],
        U0[1:-1] * C_ENERGY,
        color="#0f766e",
        linewidth=2.6,
        label=r"$U_0(x)$"
    )

    ax.plot(
        x_angstrom[1:-1],
        U[1:-1] * C_ENERGY,
        color="#dc2626",
        linestyle="--",
        linewidth=1.8,
        label=r"$U_0(x)+V(x)$"
    )

    ax.fill_between(
        x_angstrom[1:-1],
        U0[1:-1] * C_ENERGY,
        0,
        color="#14b8a6",
        alpha=0.10
    )

    wall_top = 65.0

    wall_bottom = (
        V0
        * eval_laguerre(5, L)
        * C_ENERGY
    )

    # Бесконечные стенки

    for boundary in [-L, L]:

        boundary_angstrom = (
            boundary * C_LENGTH
        )

        ax.vlines(
            boundary_angstrom,
            wall_bottom,
            wall_top,
            color="#0f766e",
            linewidth=2.5
        )

        ax.annotate(
            "",
            xy=(
                boundary_angstrom,
                wall_top + 5.0
            ),
            xytext=(
                boundary_angstrom,
                wall_top - 5.0
            ),
            arrowprops={
                "arrowstyle": "->",
                "color": "#0f766e",
                "lw": 2.5
            }
        )

    configure_axis(ax)

    ax.set_xlim(-3.15, 3.15)

    ax.set_ylim(
        wall_bottom - 10.0,
        wall_top + 10.0
    )

    ax.set_ylabel(
        "Потенциальная энергия, эВ"
    )

    ax.set_title(
        "Невозмущённый и возмущённый потенциалы №16"
    )

    ax.legend(loc="lower center")

    fig.tight_layout()

    fig.savefig(
        "01_potentials.png"
    )


# Отдельный график гауссова возмущения

def plot_perturbation():
    fig, ax = plt.subplots()

    x_angstrom = X * C_LENGTH

    perturbation_ev = (
        V * C_ENERGY
    )

    ax.plot(
        x_angstrom,
        perturbation_ev,
        color="#d97706",
        linewidth=2.5,
        label=r"$V(x)=Ae^{-x^2/d^2}$"
    )

    ax.fill_between(
        x_angstrom,
        perturbation_ev,
        0,
        color="#f59e0b",
        alpha=0.22
    )

    ax.axvline(
        D * C_LENGTH,
        linestyle="--",
        linewidth=1.2,
        color="#d97706",
        label=r"$x=\pm d$"
    )

    ax.axvline(
        -D * C_LENGTH,
        linestyle="--",
        linewidth=1.2,
        color="#d97706"
    )

    configure_axis(ax)

    ax.set_ylim(bottom=0)

    ax.set_ylabel(
        "Энергия возмущения, эВ"
    )

    ax.set_title(
        "Гауссово возмущение"
    )

    ax.legend(loc="upper right")

    fig.tight_layout()

    fig.savefig(
        "02_perturbation.png"
    )


# Увеличенная центральная область потенциала

def plot_potential_zoom():
    fig, ax = plt.subplots()

    x_angstrom = X * C_LENGTH

    ax.plot(
        x_angstrom,
        U0 * C_ENERGY,
        color="#0f766e",
        linewidth=2.5,
        label=r"$U_0(x)$"
    )

    ax.plot(
        x_angstrom,
        U * C_ENERGY,
        color="#dc2626",
        linestyle="--",
        linewidth=2.0,
        label=r"$U_0(x)+V(x)$"
    )

    ax.fill_between(
        x_angstrom,
        U0 * C_ENERGY,
        U * C_ENERGY,
        color="#f59e0b",
        alpha=0.4,
        label="Возмущение"
    )

    configure_axis(ax)

    ax.set_xlim(-0.15, 0.15)

    center_mask = (
        np.abs(x_angstrom) <= 0.15
    )

    min_energy = np.min(
        U0[center_mask] * C_ENERGY
    )

    max_energy = np.max(
        U[center_mask] * C_ENERGY
    )

    ax.set_ylim(
        min_energy - 1.0,
        max_energy + 1.0
    )

    ax.set_ylabel(
        "Потенциальная энергия, эВ"
    )

    ax.set_title(
        "Потенциал вблизи центра ямы"
    )

    ax.legend(loc="lower center")

    fig.tight_layout()

    fig.savefig(
        "03_potential_zoom.png"
    )


# Сравнение волновых функций

def plot_wavefunctions(
    perturbation_result,
    wave_comparison
):
    fig, ax = plt.subplots()

    x_angstrom = X * C_LENGTH

    psi0 = (
        perturbation_result["psi_0"]
        / np.sqrt(C_LENGTH)
    )

    psi_pt = (
        perturbation_result["psi"]
        / np.sqrt(C_LENGTH)
    )

    psi_shooting = (
        wave_comparison["psi_shooting"]
        / np.sqrt(C_LENGTH)
    )

    ax.plot(
        x_angstrom,
        psi0,
        color="#64748b",
        linestyle=":",
        linewidth=2.5,
        label="Невозмущённая функция"
    )

    ax.plot(
        x_angstrom,
        psi_pt,
        color="#2563eb",
        linewidth=2.6,
        label="Теория возмущений"
    )

    ax.plot(
        x_angstrom,
        psi_shooting,
        color="#dc2626",
        linestyle="--",
        linewidth=1.8,
        label="Метод пристрелки"
    )

    ax.fill_between(
        x_angstrom,
        psi_pt,
        0,
        color="#2563eb",
        alpha=0.10
    )

    configure_axis(ax)

    ax.set_ylabel(
        r"$\psi(x)$, Å$^{-1/2}$"
    )

    ax.set_title(
        "Сравнение волновых функций основного состояния"
    )

    ax.legend(loc="upper center")

    fig.tight_layout()

    fig.savefig(
        "04_wavefunctions.png"
    )


# Невозмущённая функция и поправка первого порядка

def plot_wavefunction_correction(
    perturbation_result
):
    fig, ax = plt.subplots()

    x_angstrom = X * C_LENGTH

    psi0 = (
        perturbation_result["psi_0"]
        / np.sqrt(C_LENGTH)
    )

    psi1 = (
        perturbation_result["psi_1"]
        / np.sqrt(C_LENGTH)
    )

    line1 = ax.plot(
        x_angstrom,
        psi0,
        color="#2563eb",
        linewidth=2.4,
        label=r"$\psi_0^{(0)}(x)$"
    )

    ax.fill_between(
        x_angstrom,
        psi0,
        0,
        color="#2563eb",
        alpha=0.12
    )

    configure_axis(ax)

    ax.set_ylabel(
        r"$\psi_0^{(0)}(x)$, Å$^{-1/2}$",
        color="#2563eb"
    )

    ax.tick_params(
        axis="y",
        labelcolor="#2563eb"
    )

    # Отдельная шкала поправки необходима
    # из-за её малой амплитуды

    ax2 = ax.twinx()

    ax2.spines["right"].set_visible(True)

    line2 = ax2.plot(
        x_angstrom,
        psi1,
        color="#d97706",
        linewidth=2.0,
        linestyle="--",
        label=r"$\psi_0^{(1)}(x)$"
    )

    ax2.set_ylabel(
        r"$\psi_0^{(1)}(x)$, Å$^{-1/2}$",
        color="#d97706"
    )

    ax2.tick_params(
        axis="y",
        labelcolor="#d97706"
    )

    ax2.ticklabel_format(
        axis="y",
        style="sci",
        scilimits=(0, 0)
    )

    lines = line1 + line2

    ax.legend(
        lines,
        [line.get_label() for line in lines],
        loc="upper center"
    )

    ax.set_title(
        "Невозмущённая функция и поправка первого порядка"
    )

    fig.tight_layout()

    fig.savefig(
        "05_wavefunction_correction.png"
    )


# Отдельный график поправки к волновой функции

def plot_first_order_correction(
    perturbation_result
):
    fig, ax = plt.subplots()

    x_angstrom = X * C_LENGTH

    psi1 = (
        perturbation_result["psi_1"]
        / np.sqrt(C_LENGTH)
    )

    ax.plot(
        x_angstrom,
        psi1,
        color="#d97706",
        linewidth=2.3,
        label=r"$\psi_0^{(1)}(x)$"
    )

    ax.fill_between(
        x_angstrom,
        psi1,
        0,
        where=psi1 >= 0,
        interpolate=True,
        color="#f59e0b",
        alpha=0.25
    )

    ax.fill_between(
        x_angstrom,
        psi1,
        0,
        where=psi1 < 0,
        interpolate=True,
        color="#7c3aed",
        alpha=0.20
    )

    configure_axis(ax)

    ax.ticklabel_format(
        axis="y",
        style="sci",
        scilimits=(0, 0)
    )

    ax.set_ylabel(
        r"$\psi_0^{(1)}(x)$, Å$^{-1/2}$"
    )

    ax.set_title(
        "Поправка первого порядка к волновой функции"
    )

    ax.legend(loc="upper right")

    fig.tight_layout()

    fig.savefig(
        "06_first_order_correction.png"
    )


# Сравнение плотностей вероятности

def plot_probability_densities(
    perturbation_result,
    wave_comparison
):
    fig, ax = plt.subplots()

    x_angstrom = X * C_LENGTH

    rho0 = (
        np.abs(
            perturbation_result["psi_0"]
        ) ** 2 / C_LENGTH
    )

    rho_pt = (
        np.abs(
            perturbation_result["psi"]
        ) ** 2 / C_LENGTH
    )

    rho_shooting = (
        np.abs(
            wave_comparison["psi_shooting"]
        ) ** 2 / C_LENGTH
    )

    ax.plot(
        x_angstrom,
        rho0,
        color="#64748b",
        linestyle=":",
        linewidth=2.5,
        label="Невозмущённая система"
    )

    ax.plot(
        x_angstrom,
        rho_pt,
        color="#0284c7",
        linewidth=2.6,
        label="Теория возмущений"
    )

    ax.plot(
        x_angstrom,
        rho_shooting,
        color="#dc2626",
        linestyle="--",
        linewidth=1.8,
        label="Метод пристрелки"
    )

    ax.fill_between(
        x_angstrom,
        rho_pt,
        0,
        color="#0284c7",
        alpha=0.12
    )

    configure_axis(ax)

    ax.set_ylim(bottom=0)

    ax.set_ylabel(
        r"$|\psi(x)|^2$, Å$^{-1}$"
    )

    ax.set_title(
        "Сравнение плотностей вероятности"
    )

    ax.legend(loc="upper center")

    fig.tight_layout()

    fig.savefig(
        "07_probability_densities.png"
    )


# График разности волновых функций

def plot_wavefunction_difference(
    wave_comparison
):
    fig, ax = plt.subplots()

    x_angstrom = X * C_LENGTH

    difference = (
        wave_comparison["difference"]
        / np.sqrt(C_LENGTH)
    )

    ax.plot(
        x_angstrom,
        difference,
        color="#7c3aed",
        linewidth=2.2,
        label=r"$\psi_{\mathrm{ТВ}}-\psi_{\mathrm{МП}}$"
    )

    ax.fill_between(
        x_angstrom,
        difference,
        0,
        color="#7c3aed",
        alpha=0.15
    )

    configure_axis(ax)

    ax.ticklabel_format(
        axis="y",
        style="sci",
        scilimits=(0, 0)
    )

    ax.set_ylabel(
        r"$\Delta\psi(x)$, Å$^{-1/2}$"
    )

    ax.set_title(
        "Разность волновых функций двух методов"
    )

    ax.legend(loc="upper right")

    fig.tight_layout()

    fig.savefig(
        "08_wavefunction_difference.png"
    )


# График изменения плотности вероятности
# при добавлении возмущения

def plot_density_change(
    perturbation_result,
    wave_comparison
):
    fig, ax = plt.subplots()

    x_angstrom = X * C_LENGTH

    rho0 = np.abs(
        perturbation_result["psi_0"]
    ) ** 2

    rho_pt = np.abs(
        perturbation_result["psi"]
    ) ** 2

    rho_shooting = np.abs(
        wave_comparison["psi_shooting"]
    ) ** 2

    change_pt = (
        rho_pt - rho0
    ) / C_LENGTH

    change_shooting = (
        rho_shooting - rho0
    ) / C_LENGTH

    ax.plot(
        x_angstrom,
        change_pt,
        color="#0284c7",
        linewidth=2.4,
        label="Теория возмущений"
    )

    ax.plot(
        x_angstrom,
        change_shooting,
        color="#dc2626",
        linestyle="--",
        linewidth=1.8,
        label="Метод пристрелки"
    )

    configure_axis(ax)

    ax.ticklabel_format(
        axis="y",
        style="sci",
        scilimits=(0, 0)
    )

    ax.set_ylabel(
        r"$\Delta|\psi(x)|^2$, Å$^{-1}$"
    )

    ax.set_title(
        "Изменение плотности вероятности"
    )

    ax.legend(loc="upper right")

    fig.tight_layout()

    fig.savefig(
        "09_density_change.png"
    )


# График сходимости поправки второго порядка

def plot_convergence(convergence):
    fig, ax = plt.subplots()

    k_values = convergence["k"]

    corrections = convergence["energy_2"]

    ax.plot(
        k_values,
        corrections,
        color="#7c3aed",
        linewidth=2.2,
        marker="o",
        markersize=5,
        markerfacecolor="#ffffff",
        markeredgewidth=1.5,
        label=r"$E_0^{(2)}(k_{\max})$"
    )

    ax.fill_between(
        k_values,
        corrections,
        0,
        color="#7c3aed",
        alpha=0.08
    )

    ax.axhline(
        corrections[-1],
        color="#64748b",
        linestyle="--",
        linewidth=1.1,
        label=f"При kmax = {len(k_values)}"
    )

    ax.set_xticks(k_values)

    ax.set_xlabel(
        r"Количество состояний $k_{\max}$"
    )

    ax.set_ylabel(
        "Поправка второго порядка, Ха"
    )

    ax.set_title(
        "Сходимость поправки второго порядка"
    )

    ax.ticklabel_format(
        axis="y",
        style="sci",
        scilimits=(0, 0)
    )

    ax.grid(True)

    ax.legend(loc="upper right")

    fig.tight_layout()

    fig.savefig(
        "10_convergence.png"
    )


# График коэффициентов смешивания состояний

def plot_mixing_coefficients(
    perturbation_result
):
    fig, ax = plt.subplots()

    coefficients = (
        perturbation_result["coefficients"][1:]
    )

    numbers = np.arange(
        1,
        len(coefficients) + 1
    )

    colors = [
        "#7c3aed" if m % 2 == 0
        else "#94a3b8"
        for m in numbers
    ]

    ax.bar(
        numbers,
        coefficients,
        color=colors,
        width=0.65,
        alpha=0.85
    )

    ax.axhline(
        0,
        color="#64748b",
        linewidth=0.8
    )

    ax.set_xticks(numbers)

    ax.set_xlabel(
        "Номер состояния m"
    )

    ax.set_ylabel(
        r"$c_m=V_{m0}/(E_0-E_m)$"
    )

    ax.set_title(
        "Коэффициенты смешивания квантовых состояний"
    )

    ax.ticklabel_format(
        axis="y",
        style="sci",
        scilimits=(0, 0)
    )

    ax.grid(
        True,
        axis="y"
    )

    fig.tight_layout()

    fig.savefig(
        "11_mixing_coefficients.png"
    )


# Сравнение поправок к энергии

def plot_energy_corrections(
    perturbation_result,
    energy_comparison
):
    fig, ax = plt.subplots()

    e1 = perturbation_result["energy_1"]
    e2 = perturbation_result["energy_2"]

    shifts = np.array([
        e1,
        e1 + e2,
        energy_comparison["shift_shooting"]
    ]) * C_ENERGY

    labels = [
        "Первый порядок",
        "Второй порядок",
        "Метод пристрелки"
    ]

    colors = [
        "#d97706",
        "#2563eb",
        "#0f766e"
    ]

    bars = ax.bar(
        labels,
        shifts,
        color=colors,
        width=0.52,
        alpha=0.85
    )

    for bar, value in zip(bars, shifts):

        ax.annotate(
            f"{value:.6e}",
            xy=(
                bar.get_x() + bar.get_width() / 2,
                value
            ),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10
        )

    ax.set_ylabel(
        "Изменение энергии, эВ"
    )

    ax.set_title(
        "Сравнение изменений энергии основного состояния"
    )

    ax.ticklabel_format(
        axis="y",
        style="sci",
        scilimits=(0, 0)
    )

    ax.grid(
        True,
        axis="y"
    )

    ax.margins(y=0.2)

    fig.tight_layout()

    fig.savefig(
        "12_energy_corrections.png"
    )


# Сохранение спектра невозмущённой системы

def save_energy_levels(states):
    rows = []

    for state in states:

        rows.append([
            state["n"],
            state["energy"],
            state["energy"] * C_ENERGY,
            state["nodes"],
            integrate(
                np.abs(state["psi"]) ** 2
            )
        ])

    np.savetxt(
        "energy_levels.csv",
        np.array(rows),
        delimiter=",",
        header=(
            "n,energy_hartree,energy_ev,"
            "nodes,normalization"
        ),
        comments="",
        fmt="%.12e"
    )


# Сохранение данных волновых функций

def save_wavefunctions(
    perturbation_result,
    wave_comparison
):
    data = np.column_stack([
        X,
        X * C_LENGTH,
        U0,
        V,
        U,
        perturbation_result["psi_0"],
        perturbation_result["psi_1"],
        perturbation_result["psi"],
        wave_comparison["psi_shooting"],
        wave_comparison["difference"],
        np.abs(
            perturbation_result["psi"]
        ) ** 2,
        np.abs(
            wave_comparison["psi_shooting"]
        ) ** 2
    ])

    np.savetxt(
        "wavefunctions.csv",
        data,
        delimiter=",",
        header=(
            "x_au,"
            "x_angstrom,"
            "U0,"
            "V,"
            "U,"
            "psi0,"
            "psi1,"
            "psi_pt,"
            "psi_shooting,"
            "psi_difference,"
            "rho_pt,"
            "rho_shooting"
        ),
        comments="",
        fmt="%.12e"
    )


# Сохранение результатов проверки сходимости

def save_convergence(convergence):
    data = np.column_stack([
        convergence["k"],
        convergence["energy_2"],
        convergence["energy_2"] * C_ENERGY,
        convergence["energy_total"],
        convergence["energy_total"] * C_ENERGY
    ])

    np.savetxt(
        "convergence.csv",
        data,
        delimiter=",",
        header=(
            "kmax,"
            "energy_second_hartree,"
            "energy_second_ev,"
            "energy_total_hartree,"
            "energy_total_ev"
        ),
        comments="",
        fmt="%.12e"
    )


# Сохранение результатов сравнения

def save_comparison(
    perturbation_result,
    energy_comparison,
    wave_comparison
):
    rows = [
        (
            "E0",
            perturbation_result["energy_0"]
        ),
        (
            "E1_correction",
            perturbation_result["energy_1"]
        ),
        (
            "E2_correction",
            perturbation_result["energy_2"]
        ),
        (
            "Energy_perturbation",
            energy_comparison["energy_pt"]
        ),
        (
            "Energy_shooting",
            energy_comparison["energy_shooting"]
        ),
        (
            "Absolute_energy_error",
            energy_comparison["absolute_error"]
        ),
        (
            "Relative_energy_error",
            energy_comparison["relative_error"]
        ),
        (
            "Energy_shift_perturbation",
            energy_comparison["shift_pt"]
        ),
        (
            "Energy_shift_shooting",
            energy_comparison["shift_shooting"]
        ),
        (
            "Relative_shift_error",
            energy_comparison["shift_relative_error"]
        ),
        (
            "Wavefunction_L2_error",
            wave_comparison["l2_error"]
        ),
        (
            "Wavefunction_max_error",
            wave_comparison["max_error"]
        ),
        (
            "Overlap",
            wave_comparison["overlap"].real
        ),
        (
            "Fidelity",
            wave_comparison["fidelity"]
        ),
        (
            "Density_L1_error",
            wave_comparison["density_l1_error"]
        ),
        (
            "Normalization_before",
            perturbation_result["norm_before"]
        ),
        (
            "Normalization_after",
            perturbation_result["norm_after"]
        )
    ]

    with open(
        "comparison.csv",
        "w",
        encoding="utf-8"
    ) as file:

        file.write("parameter,value\n")

        for name, value in rows:

            file.write(
                f"{name},{value:.12e}\n"
            )


# Сохранение квантовомеханических средних

def save_expectations(
    results
):
    parameters = [
        "normalization",
        "mean_x",
        "mean_x2",
        "mean_p",
        "mean_p2",
        "variance_x",
        "variance_p",
        "mean_t",
        "mean_u",
        "mean_energy",
        "uncertainty",
        "probability"
    ]

    with open(
        "expectations.csv",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "parameter,"
            "unperturbed,"
            "perturbation_theory,"
            "shooting\n"
        )

        for parameter in parameters:

            values = [
                np.real(result[parameter])
                for result in results
            ]

            file.write(
                parameter + ","
                + ",".join(
                    f"{value:.12e}"
                    for value in values
                )
                + "\n"
            )


# Главная функция программы

def main():
    print("=" * 76)
    print("ЛАБОРАТОРНАЯ РАБОТА №2")
    print("Стационарное уравнение Шрёдингера")
    print("Теория возмущений Рэлея — Шрёдингера")
    print("=" * 76)

    print(
        f"\nНомер потенциала: "
        f"{POTENTIAL_NUMBER}"
    )

    print(
        f"Возбуждённое состояние из лабораторной №1: "
        f"n = {N_EXCITED}"
    )

    print(
        "Исследуемое состояние лабораторной №2: "
        "основное, n = 0"
    )

    print("\nПараметры потенциальной ямы:")

    print(f"V0 = {V0:.12f} Ха")

    print(
        f"V0 = {V0 * C_ENERGY:.6f} эВ"
    )

    print(f"L = {L:.12f} а.е.")

    print(
        f"L = {L * C_LENGTH:.6f} Å"
    )

    print(f"W = {W:.6f} Ха")

    print("\nПараметры возмущения:")

    print(f"A = {A:.12f} Ха")

    print(
        f"A = {A * C_ENERGY:.12f} эВ"
    )

    print(f"d = {D:.12f} а.е.")

    print(
        f"d = {D * C_LENGTH:.12f} Å"
    )

    print("\nПараметры численного расчёта:")

    print(f"N = {N}")

    print(f"h = {H:.12e} а.е.")

    print(
        f"Количество состояний = "
        f"{NUMBER_OF_STATES}"
    )

    print(f"KMAX = {KMAX}")

    print(
        f"Шаг сканирования энергии = "
        f"{ENERGY_STEP:.6f} Ха"
    )

    print(
        f"Точность бисекции = "
        f"{EPS:.1e}"
    )

    # Решение невозмущённой задачи

    print("\n" + "=" * 76)
    print("ПОИСК СОСТОЯНИЙ НЕВОЗМУЩЁННОЙ СИСТЕМЫ")
    print("=" * 76)

    states = find_energy_levels(
        U0,
        NUMBER_OF_STATES
    )

    print_energy_levels(states)

    # Проверка ортонормированности

    overlap_matrix = check_orthogonality(
        states
    )

    # Сравнение с результатами лабораторной №1

    print("\n" + "=" * 76)
    print("СРАВНЕНИЕ С ЛАБОРАТОРНОЙ РАБОТОЙ №1")
    print("=" * 76)

    lab1_energies = {
        0: -1.264434110760,
        1: -1.264433290619,
        2: 0.026488098119
    }

    for n, reference in lab1_energies.items():

        energy = states[n]["energy"]

        print(
            f"n = {n}: "
            f"E = {energy:.12f} Ха"
        )

        print(
            f"Разность с лабораторной №1: "
            f"{abs(energy - reference):.12e} Ха"
        )

    # Построение матрицы возмущения

    print("\nВычисление матричных элементов...")

    matrix = build_perturbation_matrix(
        states
    )

    # Теория возмущений

    perturbation_result = perturbation_theory(
        states,
        matrix,
        KMAX
    )

    print_perturbation_results(
        perturbation_result
    )

    # Проверка условия малости возмущения

    check_perturbation_validity(
        states,
        matrix,
        KMAX
    )

    # Проверка сходимости

    convergence = calculate_convergence(
        states,
        matrix
    )

    # Решение возмущённой задачи методом пристрелки

    print("\n" + "=" * 76)
    print("ПРЯМОЕ РЕШЕНИЕ ВОЗМУЩЁННОЙ ЗАДАЧИ")
    print("=" * 76)

    shooting_state = shooting_ground_state()

    # Сравнение энергий

    energy_comparison = compare_energies(
        perturbation_result,
        shooting_state
    )

    # Сравнение волновых функций

    wave_comparison = compare_wavefunctions(
        perturbation_result["psi"],
        shooting_state["psi"]
    )

    print_comparison_results(
        energy_comparison,
        wave_comparison,
        shooting_state
    )

    # Средние значения для невозмущённой системы

    expectations_0 = calculate_expectations(
        perturbation_result["psi_0"],
        U0
    )

    # Средние значения по теории возмущений

    expectations_pt = calculate_expectations(
        perturbation_result["psi"],
        U
    )

    # Средние значения методом пристрелки

    expectations_shooting = calculate_expectations(
        wave_comparison["psi_shooting"],
        U
    )

    print_expectations(
        "НЕВОЗМУЩЁННОЕ ОСНОВНОЕ СОСТОЯНИЕ",
        expectations_0
    )

    print_expectations(
        "ОСНОВНОЕ СОСТОЯНИЕ ПО ТЕОРИИ ВОЗМУЩЕНИЙ",
        expectations_pt
    )

    print_expectations(
        "ОСНОВНОЕ СОСТОЯНИЕ МЕТОДОМ ПРИСТРЕЛКИ",
        expectations_shooting
    )

    # Проверка средней энергии

    print("\n" + "=" * 76)
    print("ДОПОЛНИТЕЛЬНЫЕ ПРОВЕРКИ")
    print("=" * 76)

    print(
        f"<H> невозмущённого состояния - E0 = "
        f"{expectations_0['mean_energy'] - states[0]['energy']:.12e} Ха"
    )

    print(
        f"<H> прямого решения - E = "
        f"{expectations_shooting['mean_energy'] - shooting_state['energy']:.12e} Ха"
    )

    print(
        f"<H> приближённой функции - E(ТВ) = "
        f"{expectations_pt['mean_energy'] - perturbation_result['energy_total']:.12e} Ха"
    )

    print(
        f"<ψ0(0)|ψ0(1)> = "
        f"{integrate(perturbation_result['psi_0'] * perturbation_result['psi_1']):.12e}"
    )

    # Построение графиков

    configure_plots()

    plot_potentials()

    plot_perturbation()

    plot_potential_zoom()

    plot_wavefunctions(
        perturbation_result,
        wave_comparison
    )

    plot_wavefunction_correction(
        perturbation_result
    )

    plot_first_order_correction(
        perturbation_result
    )

    plot_probability_densities(
        perturbation_result,
        wave_comparison
    )

    plot_wavefunction_difference(
        wave_comparison
    )

    plot_density_change(
        perturbation_result,
        wave_comparison
    )

    plot_convergence(
        convergence
    )

    plot_mixing_coefficients(
        perturbation_result
    )

    plot_energy_corrections(
        perturbation_result,
        energy_comparison
    )

    # Сохранение результатов

    save_energy_levels(states)

    save_wavefunctions(
        perturbation_result,
        wave_comparison
    )

    save_convergence(
        convergence
    )

    save_comparison(
        perturbation_result,
        energy_comparison,
        wave_comparison
    )

    save_expectations([
        expectations_0,
        expectations_pt,
        expectations_shooting
    ])

    np.savetxt(
        "perturbation_matrix.csv",
        matrix,
        delimiter=",",
        fmt="%.12e"
    )

    np.savetxt(
        "overlap_matrix.csv",
        overlap_matrix,
        delimiter=",",
        fmt="%.12e"
    )

    print("\n" + "=" * 76)
    print("РАСЧЁТ ЗАВЕРШЁН")
    print("=" * 76)

    print("\nГрафики и численные результаты сохранены.")

    plt.show()


if __name__ == "__main__":
    main()