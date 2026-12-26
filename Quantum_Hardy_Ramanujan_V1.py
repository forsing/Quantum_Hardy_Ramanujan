# Quantum_Hardy_Ramanujan 



# ======================================================================
# Quantum_Hardy_Ramanujan_V1.py
# ======================================================================
#
# Quantum Hardy Ramanujan V1
#
# Hardy-Ramanujan Number 1729
# Taxicab Geometry
# Equal Sums of Three Cubes
# Adaptive Historical Transition Memory
# Qiskit Coherent Representation Interference
# Exact Triple Distribution
# Exact Global MAP
#
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro | 16 GB RAM
#
# Lokalna kvantna simulacija.
# Bez klasicnog ML regresora.
# Bez klasifikatora.
# Bez slucajnog generisanja kombinacija.
# Bez Statevector -> 7 x 39 projekcije.
#
# ======================================================================


import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import math
import random
import re

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator, Statevector


# ======================================================================
# REPRODUKTIVNOST
# ======================================================================

random.seed(39)
np.random.seed(39)


# ======================================================================
# CSV
# ======================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_2994.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_plus_1750.csv"),
)



# ======================================================================
# KONFIGURACIJA
# ======================================================================

N = 39
K = 7

TRIPLE_SIZE = 3

TOTAL = math.comb(N, K)

TOTAL_TRIPLES = math.comb(
    N,
    TRIPLE_SIZE
)

TRIPLES_PER_DRAW = math.comb(
    K,
    TRIPLE_SIZE
)

COMPLETIONS = math.comb(
    N - TRIPLE_SIZE,
    K - TRIPLE_SIZE
)

TRAIN_RATIO = 0.70
VALID_RATIO = 0.15

MAX_RUN = 4

MAP_BLOCK = 65536

QUBITS = 3
DIM = 1 << QUBITS

DETAILS = False

TOL = 1.0e-9

LINE = "=" * 66


# ======================================================================
# PARAMETRI KVANTNOG MODELA
# ======================================================================

@dataclass(frozen=True)
class Parameters:

    transition_weight: float
    encoding_angle: float
    mixing_angle: float
    measurement: float


PARAMETERS = (

    Parameters(
        0.50,
        0.30,
        math.pi / 4.0,
        0.80
    ),

    Parameters(
        1.00,
        0.45,
        math.pi / 3.0,
        0.75
    ),

    Parameters(
        2.00,
        0.60,
        math.pi / 2.0,
        0.70
    ),

    Parameters(
        4.00,
        0.75,
        2.0 * math.pi / 3.0,
        0.65
    ),

    Parameters(
        8.00,
        0.90,
        3.0 * math.pi / 4.0,
        0.60
    ),

    Parameters(
        1.00,
        -0.30,
        math.pi / 4.0,
        0.80
    ),

    Parameters(
        2.00,
        -0.45,
        math.pi / 2.0,
        0.75
    ),

    Parameters(
        4.00,
        -0.60,
        2.0 * math.pi / 3.0,
        0.70
    ),

)


# ======================================================================
# POMOCNE FUNKCIJE
# ======================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def format_numbers(numbers):

    return " ".join(
        f"{int(x):02d}"
        for x in numbers
    )


def longest_run(numbers):

    numbers = tuple(
        sorted(int(x) for x in numbers)
    )

    if not numbers:
        return 0

    result = 1
    current = 1

    for previous, following in zip(
        numbers,
        numbers[1:]
    ):

        if following == previous + 1:
            current += 1
        else:
            current = 1

        result = max(
            result,
            current
        )

    return result


def check_probability(value):

    value = float(value)

    require(
        math.isfinite(value),
        "Verovatnoca nije konacna."
    )

    require(
        0.0 < value <= 1.0 + TOL,
        "Verovatnoca je van dozvoljenih granica."
    )

    return value


# ======================================================================
# UCITAVANJE CSV
# ======================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV nije pronadjen: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as handle:

        for line_number, line in enumerate(
            handle,
            start=1
        ):

            line = line.strip()

            if not line:
                continue

            line = line.replace('"', "")

            tokens = [
                token
                for token in re.split(
                    r"[,;\s]+",
                    line
                )
                if token
            ]

            if len(tokens) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"ocekujem tacno {K} brojeva."
                )

            try:

                numbers = [
                    int(token)
                    for token in tokens
                ]

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan ceo broj."
                ) from error

            if len(set(numbers)) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "ponovljeni brojevi."
                )

            if min(numbers) < 1 or max(numbers) > N:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "broj izvan intervala 1-39."
                )

            rows.append(
                sorted(x - 1 for x in numbers)
            )

    require(
        len(rows) >= 100,
        f"{path.name}: nedovoljno istorijskih kola."
    )

    return np.asarray(
        rows,
        dtype=np.int16
    )


# ======================================================================
# HARDY-RAMANUJAN GEOMETRIJA
# ======================================================================
#
# Originalni identitet:
#
# 1729 = 1^3 + 12^3
#      = 9^3 + 10^3
#
# Prosirenje na trojke:
#
# C(a,b,c) = a^3 + b^3 + c^3
#
# Sve trojke sa jednakim C pripadaju istoj grupi.
#
# Za Loto 7/39 postoji:
#
# 9139 razlicitih trojki
# 743 grupe sa vise predstavljanja
# 1554 trojke u visestrukim grupama
#
# Maksimalna velicina grupe je 4.
#
# ======================================================================

@dataclass
class CubeGeometry:

    n: int

    triples: np.ndarray

    triple_lookup: np.ndarray

    cube_sums: np.ndarray

    group_values: np.ndarray

    group_of: np.ndarray

    group_sizes: np.ndarray

    grouped_indices: dict

    position_triples: tuple

    total_triples: int

    total_groups: int

    multiple_groups: int

    multiple_triples: int

    maximum_group_size: int


def build_cube_geometry(
    n,
    k
):

    triples = np.asarray(
        list(
            combinations(
                range(n),
                3
            )
        ),
        dtype=np.int16
    )

    total_triples = len(triples)

    require(
        total_triples == math.comb(n, 3),
        "Neispravan broj trojki."
    )

    # U geometriji se koriste pravi brojevi 1..n.
    # Indeksi unutar programa ostaju 0..n-1.

    actual = (
        triples.astype(np.int64) + 1
    )

    cube_sums = (
        actual[:, 0] ** 3
        + actual[:, 1] ** 3
        + actual[:, 2] ** 3
    )

    group_values, group_of, group_sizes = (
        np.unique(
            cube_sums,
            return_inverse=True,
            return_counts=True
        )
    )

    group_of = np.asarray(
        group_of,
        dtype=np.int32
    ).reshape(-1)

    group_sizes = np.asarray(
        group_sizes,
        dtype=np.int32
    )

    total_groups = len(group_values)

    maximum_group_size = int(
        group_sizes.max()
    )

    require(
        maximum_group_size <= 4,
        "Potrebno je vise od dva kubita za predstavljanje."
    )

    # Svaka sortirana trojka ima jedinstveni indeks.

    lookup = np.full(
        (n, n, n),
        -1,
        dtype=np.int32
    )

    lookup[
        triples[:, 0],
        triples[:, 1],
        triples[:, 2]
    ] = np.arange(
        total_triples,
        dtype=np.int32
    )

    order = np.argsort(
        group_of,
        kind="stable"
    )

    offsets = np.concatenate(
        (
            np.asarray(
                [0],
                dtype=np.int64
            ),
            np.cumsum(
                group_sizes,
                dtype=np.int64
            )
        )
    )

    grouped_indices = {}

    for size in range(
        1,
        maximum_group_size + 1
    ):

        selected_groups = np.flatnonzero(
            group_sizes == size
        )

        if len(selected_groups) == 0:
            continue

        members = np.stack(
            [
                order[
                    offsets[group]:
                    offsets[group + 1]
                ]
                for group in selected_groups
            ]
        )

        grouped_indices[size] = (
            members.astype(
                np.int32
            )
        )

    multiple_groups = int(
        np.count_nonzero(
            group_sizes > 1
        )
    )

    multiple_triples = int(
        group_sizes[
            group_sizes > 1
        ].sum()
    )

    position_triples = tuple(
        combinations(
            range(k),
            3
        )
    )

    geometry = CubeGeometry(
        n=n,
        triples=triples,
        triple_lookup=lookup,
        cube_sums=cube_sums,
        group_values=group_values,
        group_of=group_of,
        group_sizes=group_sizes,
        grouped_indices=grouped_indices,
        position_triples=position_triples,
        total_triples=total_triples,
        total_groups=total_groups,
        multiple_groups=multiple_groups,
        multiple_triples=multiple_triples,
        maximum_group_size=maximum_group_size
    )

    check_cube_geometry(
        geometry
    )

    return geometry


def check_cube_geometry(
    geometry
):

    covered = []

    for size, indices in (
        geometry.grouped_indices.items()
    ):

        require(
            indices.shape[1] == size,
            "Neispravna velicina grupe kubova."
        )

        values = geometry.cube_sums[
            indices
        ]

        require(
            np.all(
                values == values[:, :1]
            ),
            "Grupa sadrzi razlicite zbirove kubova."
        )

        covered.append(
            indices.ravel()
        )

    covered = np.concatenate(
        covered
    )

    require(
        np.array_equal(
            np.sort(covered),
            np.arange(
                geometry.total_triples
            )
        ),
        "Neke trojke nedostaju ili su duplirane."
    )

    if geometry.n == N:

        require(
            geometry.total_triples == 9139,
            "Pogresan broj trojki za 7/39."
        )

        require(
            geometry.multiple_groups == 743,
            "Pogresan broj visestrukih zbirova kubova."
        )

        require(
            geometry.multiple_triples == 1554,
            "Pogresan broj alternativnih predstavljanja."
        )

        require(
            geometry.maximum_group_size == 4,
            "Pogresna maksimalna velicina grupe."
        )


# ======================================================================
# INDEKSI TROJKI ISTORIJSKIH KOMBINACIJA
# ======================================================================

def draw_triple_indices(
    draws,
    geometry
):

    count = len(draws)

    positions = geometry.position_triples

    result = np.empty(
        (count, len(positions)),
        dtype=np.int32
    )

    lookup = geometry.triple_lookup

    for column, (a, b, c) in enumerate(
        positions
    ):

        result[:, column] = lookup[
            draws[:, a],
            draws[:, b],
            draws[:, c]
        ]

    require(
        np.all(result >= 0),
        "Istorijska trojka nije pronadjena."
    )

    require(
        np.all(
            result < geometry.total_triples
        ),
        "Indeks trojke je izvan prostora."
    )

    return result


# ======================================================================
# QISKIT HARDY-RAMANUJAN MIXER
# ======================================================================
#
# q0, q1 = registar predstavljanja zbira kubova
# q2     = interferometrijski kubit
#
# Jedan zbir kubova ima m predstavljanja.
#
# |s_m> = (1/sqrt(m)) sum_j |j>
#
# Simetricni mod ostaje nepromenjen.
#
# Ortogonalni modovi dobijaju fazu exp(-i*gamma).
#
# U_m = |s_m><s_m|
#       + exp(-i*gamma)(I - |s_m><s_m|)
#
# Realizacija koristi promenu baze,
# kontrolisanu fazu i povratak u pocetnu bazu.
#
# Za m=1 postoje samo referentna i naucena
# amplituda iste trojke.
#
# ======================================================================

def symmetric_basis(size):

    require(
        1 <= size <= 4,
        "Neispravna dimenzija kvantne grupe."
    )

    identity = np.eye(
        4,
        dtype=np.complex128
    )

    if size == 1:
        return identity

    first = np.zeros(
        4,
        dtype=np.complex128
    )

    first[0] = 1.0

    symmetric = np.zeros(
        4,
        dtype=np.complex128
    )

    symmetric[:size] = (
        1.0 / math.sqrt(size)
    )

    difference = (
        first - symmetric
    )

    difference /= np.linalg.norm(
        difference
    )

    basis = (
        identity
        -
        2.0
        * np.outer(
            difference,
            difference.conj()
        )
    )

    require(
        np.allclose(
            basis @ first,
            symmetric,
            atol=TOL,
            rtol=0.0
        ),
        "Simetricna baza nije ispravna."
    )

    require(
        np.allclose(
            basis.conj().T @ basis,
            identity,
            atol=TOL,
            rtol=0.0
        ),
        "Simetricna baza nije unitarna."
    )

    return basis


@lru_cache(maxsize=None)
def quantum_group_operator(
    size,
    mixing_angle
):

    size = int(size)

    basis = symmetric_basis(
        size
    )

    circuit = QuantumCircuit(
        QUBITS
    )

    # Promena baze registra predstavljanja.

    circuit.append(
        UnitaryGate(
            basis,
            label="HR-Basis"
        ),
        [0, 1]
    )

    # Fazna rotacija ortogonalnih modova
    # samo na naucenoj putanji.

    circuit.p(
        -float(mixing_angle),
        2
    )

    # Ponistavanje faze simetricnog moda.
    #
    # Nakon X operacija oznaceno stanje |00>
    # prelazi u |11>.

    circuit.x(0)
    circuit.x(1)

    circuit.mcp(
        float(mixing_angle),
        [0, 1],
        2
    )

    circuit.x(0)
    circuit.x(1)

    # Povratak iz simetricne baze.

    circuit.append(
        UnitaryGate(
            basis.conj().T,
            label="HR-Inverse"
        ),
        [0, 1]
    )

    # Relativna interferometrijska faza.

    circuit.p(
        -math.pi / 2.0,
        2
    )

    # Objedinjavanje referentne i naucene putanje.

    circuit.h(2)

    operator = np.asarray(
        Operator(circuit).data,
        dtype=np.complex128
    )

    require(
        np.allclose(
            operator.conj().T @ operator,
            np.eye(DIM),
            atol=TOL,
            rtol=0.0
        ),
        "Ramanujan Qiskit operator nije unitaran."
    )

    active = np.concatenate(
        (
            np.arange(size),
            np.arange(size) + 4
        )
    )

    inactive = np.setdiff1d(
        np.arange(DIM),
        active
    )

    if len(inactive) > 0:

        leakage = float(
            np.max(
                np.abs(
                    operator[
                        np.ix_(
                            inactive,
                            active
                        )
                    ]
                )
            )
        )

        require(
            leakage < TOL,
            "Curenje amplituda iz grupe predstavljanja."
        )

    active_operator = operator[
        np.ix_(
            active,
            active
        )
    ].copy()

    active_operator.setflags(
        write=False
    )

    return active_operator


# ======================================================================
# QISKIT KVANTNA MASA GRUPE
# ======================================================================
#
# Ulazno stanje:
#
# |psi> =
#
# 1/sqrt(2m) sum_j
# (
#    |0,j> + exp(i*theta_j)|1,j>
# )
#
# Posle Qiskit interferencije:
#
# mass_j = m * (
#     |amplitude(0,j)|^2
#     + measurement * |amplitude(1,j)|^2
# )
#
# Faktor m uklanja vestacko umanjenje pojedinacne
# trojke samo zato sto pripada vecoj grupi.
#
# ======================================================================

def quantum_group_masses(
    phases,
    mixing_angle,
    measurement
):

    phases = np.asarray(
        phases,
        dtype=np.float64
    )

    require(
        phases.ndim == 2,
        "Neispravan oblik grupnih faza."
    )

    rows, size = phases.shape

    operator = quantum_group_operator(
        size,
        mixing_angle
    )

    reference = np.ones(
        (rows, size),
        dtype=np.complex128
    )

    learned = np.exp(
        1j * phases
    )

    state = np.concatenate(
        (
            reference,
            learned
        ),
        axis=1
    )

    state /= math.sqrt(
        2.0 * size
    )

    output = (
        state @ operator.T
    )

    zero = output[:, :size]

    one = output[:, size:]

    masses = size * (
        np.abs(zero) ** 2
        +
        measurement
        * np.abs(one) ** 2
    )

    require(
        np.all(np.isfinite(masses)),
        "Nekonacne Qiskit mase."
    )

    require(
        np.all(masses > 0.0),
        "Nepozitivna kvantna masa trojke."
    )

    return masses


# ======================================================================
# ADAPTIVNA MEMORIJA ISTORIJSKIH PRELAZA
# ======================================================================
#
# Svako kolo sadrzi 35 trojki.
#
# Prethodno kolo opisano je skupom njegovih
# Hardy-Ramanujan grupa.
#
# Za predikciju trazimo ranije kontekste
# koji dele iste zbirove kubova.
#
# Memorija koristi ono sto je posle tih
# istorijskih konteksta stvarno usledilo.
#
# Nijedan buduci rezultat ne ulazi u memoriju.
#
# Izbegavamo ogromnu gustu matricu svih prelaza
# koriscenjem obrnutog indeksa grupa.
#
# ======================================================================

@dataclass
class TransitionEvidence:

    global_counts: np.ndarray

    matched_counts: np.ndarray

    global_mean: float

    matched_mean: float

    matches: int

    observations: int


class RamanujanMemory:

    def __init__(
        self,
        geometry,
        triple_ids
    ):

        self.geometry = geometry

        self.triple_ids = triple_ids

        self.count = len(
            triple_ids
        )

        self.width = triple_ids.shape[1]

        self.groups = tuple(
            np.unique(
                geometry.group_of[row]
            ).astype(
                np.int32
            )
            for row in triple_ids
        )

        self.postings = [
            []
            for _ in range(
                geometry.total_groups
            )
        ]

        self.global_counts = np.zeros(
            geometry.total_triples,
            dtype=np.float64
        )

        self.transitions = 0

        self.last_processed = 0

    def observe(
        self,
        target_index
    ):

        target_index = int(
            target_index
        )

        require(
            target_index == self.last_processed + 1,
            "Prekinuta hronologija kvantne memorije."
        )

        require(
            1 <= target_index < self.count,
            "Neispravan istorijski prelaz."
        )

        source_index = (
            target_index - 1
        )

        target = self.triple_ids[
            target_index
        ]

        # Trojke unutar jedne sedmorke su jedinstvene.

        self.global_counts[
            target
        ] += 1.0

        # Izvorna grupa pokazuje na stvarni
        # istorijski rezultat koji je usledio.

        for group in self.groups[
            source_index
        ]:

            self.postings[
                int(group)
            ].append(
                target_index
            )

        self.transitions += 1

        self.last_processed = (
            target_index
        )

    def advance(
        self,
        last_target
    ):

        last_target = int(
            last_target
        )

        require(
            self.last_processed <= last_target < self.count,
            "Neispravna granica istorijske memorije."
        )

        while self.last_processed < last_target:

            self.observe(
                self.last_processed + 1
            )

    def evidence(
        self,
        source_index
    ):

        source_index = int(
            source_index
        )

        require(
            source_index == self.last_processed,
            "Predikcija ne odgovara poslednjem poznatom kolu."
        )

        query_groups = self.groups[
            source_index
        ]

        lists = [
            self.postings[int(group)]
            for group in query_groups
            if self.postings[int(group)]
        ]

        size = self.geometry.total_triples

        if lists:

            matched_targets = np.concatenate(
                [
                    np.asarray(
                        values,
                        dtype=np.int32
                    )
                    for values in lists
                ]
            )

            require(
                int(matched_targets.max())
                <= source_index,
                "Buduci rezultat je usao u grupnu memoriju."
            )

            # Ako istorijski kontekst deli vise
            # zbirnih grupa sa trenutnim kolom,
            # njegov prelaz ucestvuje vise puta.

            matched_triples = (
                self.triple_ids[
                    matched_targets
                ].ravel()
            )

            matched_counts = np.bincount(
                matched_triples,
                minlength=size
            ).astype(
                np.float64
            )

            matches = len(
                matched_targets
            )

        else:

            matched_counts = np.zeros(
                size,
                dtype=np.float64
            )

            matches = 0

        global_mean = (
            self.transitions
            * self.width
            / size
        )

        matched_mean = (
            matches
            * self.width
            / size
        )

        require(
            abs(
                float(self.global_counts.sum())
                - self.transitions * self.width
            ) < 1.0e-8,
            "Nepotpuna globalna memorija trojki."
        )

        require(
            abs(
                float(matched_counts.sum())
                - matches * self.width
            ) < 1.0e-8,
            "Nepotpuna memorija grupnih prelaza."
        )

        return TransitionEvidence(
            global_counts=self.global_counts,
            matched_counts=matched_counts,
            global_mean=global_mean,
            matched_mean=matched_mean,
            matches=matches,
            observations=self.transitions
        )


# ======================================================================
# FAZNO KODIRANJE ISTORIJSKIH PRELAZA
# ======================================================================
#
# Globalna memorija i kontekstualna memorija
# odredjuju relativnu fazu svake trojke.
#
# Centriranje koristi srednju masu svih trojki
# konkretne istorijske memorije.
#
# Ne koristi se pretpostavka normalne raspodele.
#
# Arctan ogranicava fazni domen.
#
# ======================================================================

def encode_phases(
    evidence,
    parameters
):

    global_residual = (
        evidence.global_counts
        - evidence.global_mean
    ) / math.sqrt(
        1.0 + evidence.global_mean
    )

    matched_residual = (
        evidence.matched_counts
        - evidence.matched_mean
    ) / math.sqrt(
        1.0 + evidence.matched_mean
    )

    weight = parameters.transition_weight

    combined = (
        global_residual
        + weight * matched_residual
    ) / math.sqrt(
        1.0 + weight ** 2
    )

    phases = (
        parameters.encoding_angle
        * np.arctan(combined)
    )

    require(
        np.all(np.isfinite(phases)),
        "Nekonacne faze Hardy-Ramanujan memorije."
    )

    return phases


# ======================================================================
# KVANTNA RASPODELA SVIH TROJKI
# ======================================================================

def quantum_triple_masses(
    geometry,
    evidence,
    parameters
):

    phases = encode_phases(
        evidence,
        parameters
    )

    masses = np.empty(
        geometry.total_triples,
        dtype=np.float64
    )

    for size, indices in (
        geometry.grouped_indices.items()
    ):

        grouped_phases = phases[
            indices
        ]

        result = quantum_group_masses(
            phases=grouped_phases,
            mixing_angle=parameters.mixing_angle,
            measurement=parameters.measurement
        )

        masses[indices] = result

    require(
        np.all(np.isfinite(masses)),
        "Raspodela trojki sadrzi NaN ili Inf."
    )

    require(
        np.all(masses > 0.0),
        "Raspodela trojki sadrzi nepozitivnu masu."
    )

    return masses


# ======================================================================
# EXACT JOINT DISTRIBUTION
# ======================================================================
#
# Za sedmorku S:
#
# score(S) = sum_{T subset S, |T|=3} mass(T)
#
# Svaka sedmorka sadrzi 35 trojki.
#
# Svaka konkretna trojka pojavljuje se u:
#
# C(39-3,7-3) = C(36,4)
#
# razlicitih sedmorki.
#
# Zbog toga je tacna normalizacija:
#
# Z = C(36,4) * sum_T mass(T)
#
# P(S) = score(S) / Z
#
# ======================================================================

def exact_partition(
    masses,
    n,
    k
):

    completions = math.comb(
        n - 3,
        k - 3
    )

    total = math.fsum(
        float(x)
        for x in masses
    )

    partition = (
        completions * total
    )

    require(
        math.isfinite(partition)
        and partition > 0.0,
        "Neispravna normalizacija sedmorki."
    )

    return partition


def combination_score(
    indices,
    masses,
    geometry
):

    indices = tuple(
        sorted(int(x) for x in indices)
    )

    lookup = geometry.triple_lookup

    score = 0.0

    for a, b, c in combinations(
        indices,
        3
    ):

        triple_index = int(
            lookup[a, b, c]
        )

        require(
            triple_index >= 0,
            "Nepostojeca trojka u kombinaciji."
        )

        score += float(
            masses[triple_index]
        )

    return score


def observed_probability(
    triple_ids,
    masses,
    partition
):

    score = float(
        masses[triple_ids].sum()
    )

    return check_probability(
        score / partition
    )


# ======================================================================
# HRONOLOSKA VALIDACIJA
# ======================================================================

@dataclass
class ValidationResult:

    parameters: Parameters

    validation_nll: float


def chronological_validation(
    geometry,
    triple_ids,
    train_end,
    valid_end
):

    require(
        2 <= train_end < valid_end <= len(triple_ids),
        "Neispravan validacioni interval."
    )

    # Samo trening i validacija.

    local_ids = triple_ids[
        :valid_end
    ]

    memory = RamanujanMemory(
        geometry,
        local_ids
    )

    memory.advance(
        train_end - 1
    )

    losses = np.zeros(
        len(PARAMETERS),
        dtype=np.float64
    )

    for t in range(
        train_end,
        valid_end
    ):

        # Za predikciju t koristimo poslednje
        # poznato kolo t-1.

        evidence = memory.evidence(
            t - 1
        )

        for index, parameters in enumerate(
            PARAMETERS
        ):

            masses = quantum_triple_masses(
                geometry,
                evidence,
                parameters
            )

            partition = (
                COMPLETIONS
                * float(masses.sum())
            )

            probability = observed_probability(
                triple_ids[t],
                masses,
                partition
            )

            losses[index] -= math.log(
                probability
            )

        # Tek nakon ocenjivanja svih parametara
        # stvarni rezultat ulazi u memoriju.

        memory.observe(t)

    losses /= (
        valid_end - train_end
    )

    require(
        np.all(np.isfinite(losses)),
        "Validacioni NLL nije konacan."
    )

    best = int(
        np.argmin(losses)
    )

    if DETAILS:

        for parameters, loss in zip(
            PARAMETERS,
            losses
        ):

            print(
                "PARAM",
                parameters,
                f"NLL {loss:.8f}"
            )

    return ValidationResult(
        parameters=PARAMETERS[best],
        validation_nll=float(losses[best])
    )


# ======================================================================
# HRONOLOSKI TEST I ZAVRSNA MEMORIJA
# ======================================================================

def chronological_test(
    geometry,
    triple_ids,
    parameters,
    valid_end
):

    count = len(
        triple_ids
    )

    require(
        2 <= valid_end < count,
        "Neispravan test interval."
    )

    memory = RamanujanMemory(
        geometry,
        triple_ids
    )

    memory.advance(
        valid_end - 1
    )

    losses = []

    for t in range(
        valid_end,
        count
    ):

        evidence = memory.evidence(
            t - 1
        )

        masses = quantum_triple_masses(
            geometry,
            evidence,
            parameters
        )

        partition = (
            COMPLETIONS
            * float(masses.sum())
        )

        probability = observed_probability(
            triple_ids[t],
            masses,
            partition
        )

        losses.append(
            -math.log(probability)
        )

        memory.observe(t)

    require(
        memory.transitions == count - 1,
        "Zavrsna memorija ne sadrzi sve prelaze."
    )

    test_nll = float(
        np.mean(losses)
    )

    require(
        math.isfinite(test_nll),
        "Test NLL nije konacan."
    )

    return (
        test_nll,
        memory
    )


# ======================================================================
# TACNE MARGINALNE VEROVATNOCE
# ======================================================================
#
# Za broj i postoje dve vrste trojki:
#
# 1. Trojke koje sadrze i.
# 2. Trojke koje ne sadrze i.
#
# Broj sedmorki koje istovremeno sadrze
# konkretnu trojku i broj i:
#
# C(n-3,k-3) za prvu vrstu.
# C(n-4,k-4) za drugu vrstu.
#
# ======================================================================

def exact_marginals(
    geometry,
    masses,
    partition,
    k
):

    n = geometry.n

    included = np.zeros(
        n,
        dtype=np.float64
    )

    for column in range(3):

        included += np.bincount(
            geometry.triples[:, column],
            weights=masses,
            minlength=n
        )

    total = float(
        masses.sum()
    )

    excluded = (
        total - included
    )

    first_count = math.comb(
        n - 3,
        k - 3
    )

    second_count = math.comb(
        n - 4,
        k - 4
    )

    marginals = (
        first_count * included
        + second_count * excluded
    ) / partition

    require(
        np.all(np.isfinite(marginals)),
        "Marginalne verovatnoce nisu konacne."
    )

    require(
        np.all(marginals >= -TOL),
        "Negativna marginalna verovatnoca."
    )

    require(
        np.all(marginals <= 1.0 + TOL),
        "Marginalna verovatnoca veca od jedan."
    )

    require(
        abs(
            float(marginals.sum())
            - k
        ) < 1.0e-8,
        "Zbir marginalnih verovatnoca nije sedam."
    )

    return marginals


# ======================================================================
# EXACT GLOBAL MAP
# ======================================================================
#
# Koristi se podela sedmorke:
#
# S = (a,b,c,p,d,e,f)
#
# a < b < c < p < d < e < f
#
# p je cetvrti broj sedmorke.
#
# Svaka sedmorka postoji tacno jednom.
#
# Za svaki blok izracunava se svih 35
# kvantnih doprinosa trojki.
#
# ======================================================================

def triple_array(
    start,
    stop
):

    count = stop - start

    if count < 3:

        return np.empty(
            (0, 3),
            dtype=np.int16
        )

    result = np.asarray(
        list(
            combinations(
                range(start, stop),
                3
            )
        ),
        dtype=np.int16
    )

    require(
        len(result) == math.comb(
            count,
            3
        ),
        "Neispravan broj parcijalnih trojki."
    )

    return result


def combination_blocks(
    n,
    block_size
):

    require(
        n >= 7,
        "Nedovoljno brojeva za kombinaciju."
    )

    require(
        block_size > 0,
        "Neispravna velicina bloka."
    )

    for pivot in range(
        3,
        n - 3
    ):

        left = triple_array(
            0,
            pivot
        )

        right = triple_array(
            pivot + 1,
            n
        )

        left_count = len(left)
        right_count = len(right)

        if left_count == 0 or right_count == 0:
            continue

        total = (
            left_count
            * right_count
        )

        for start in range(
            0,
            total,
            block_size
        ):

            stop = min(
                start + block_size,
                total
            )

            flat = np.arange(
                start,
                stop,
                dtype=np.int64
            )

            left_index = (
                flat // right_count
            )

            right_index = (
                flat % right_count
            )

            block = np.empty(
                (len(flat), 7),
                dtype=np.int16
            )

            block[:, :3] = left[
                left_index
            ]

            block[:, 3] = pivot

            block[:, 4:] = right[
                right_index
            ]

            yield block


def block_quantum_scores(
    block,
    masses,
    geometry
):

    scores = np.zeros(
        len(block),
        dtype=np.float64
    )

    lookup = geometry.triple_lookup

    for a, b, c in (
        geometry.position_triples
    ):

        indices = lookup[
            block[:, a],
            block[:, b],
            block[:, c]
        ]

        scores += masses[
            indices
        ]

    return scores


def forbidden_runs(
    block,
    max_run
):

    width = (
        max_run + 1
    )

    result = np.zeros(
        len(block),
        dtype=bool
    )

    for start in range(
        block.shape[1] - width + 1
    ):

        result |= (
            block[:, start + width - 1]
            - block[:, start]
            == max_run
        )

    return result


@dataclass
class MAPResult:

    indices: tuple

    score: float

    probability: float

    visited: int

    allowed: int

    direct_partition: float


def exact_global_map(
    geometry,
    masses,
    partition,
    max_run=MAX_RUN,
    block_size=MAP_BLOCK
):

    n = geometry.n

    require(
        len(geometry.position_triples) == 35,
        "MAP zahteva 35 trojki po sedmorki."
    )

    require(
        len(masses) == geometry.total_triples,
        "Pogresna dimenzija kvantnih masa."
    )

    best_score = -math.inf
    best_indices = None

    visited = 0
    allowed = 0

    partial_sums = []

    for block in combination_blocks(
        n,
        block_size
    ):

        scores = block_quantum_scores(
            block,
            masses,
            geometry
        )

        require(
            np.all(np.isfinite(scores)),
            "MAP sadrzi neispravne mase."
        )

        require(
            np.all(scores > 0.0),
            "MAP sadrzi nepozitivnu masu."
        )

        visited += len(block)

        # Direktna normalizacija svih kombinacija.
        # Izvrsava se pre NEXT ogranicenja.

        partial_sums.append(
            float(
                scores.sum(
                    dtype=np.float64
                )
            )
        )

        forbidden = forbidden_runs(
            block,
            max_run
        )

        allowed += (
            len(block)
            - int(np.count_nonzero(forbidden))
        )

        scores[forbidden] = -np.inf

        position = int(
            np.argmax(scores)
        )

        score = float(
            scores[position]
        )

        if not math.isfinite(score):
            continue

        indices = tuple(
            int(x)
            for x in block[position]
        )

        if (
            score > best_score
            or
            (
                score == best_score
                and
                (
                    best_indices is None
                    or indices < best_indices
                )
            )
        ):

            best_score = score
            best_indices = indices

    require(
        visited == math.comb(n, 7),
        "Globalna pretraga nije pregledala sve sedmorke."
    )

    require(
        best_indices is not None,
        "Globalni maksimum nije pronadjen."
    )

    require(
        longest_run(best_indices) <= max_run,
        "MAP sadrzi nedozvoljen niz."
    )

    direct_partition = math.fsum(
        partial_sums
    )

    require(
        math.isclose(
            direct_partition,
            partition,
            rel_tol=1.0e-9,
            abs_tol=1.0e-8
        ),
        "Direktna i kombinatorna normalizacija se razlikuju."
    )

    direct_score = combination_score(
        best_indices,
        masses,
        geometry
    )

    require(
        math.isclose(
            direct_score,
            best_score,
            rel_tol=1.0e-10,
            abs_tol=1.0e-10
        ),
        "MAP nije dosledan direktnom zbiru 35 trojki."
    )

    probability = check_probability(
        direct_score / partition
    )

    return MAPResult(
        indices=best_indices,
        score=direct_score,
        probability=probability,
        visited=visited,
        allowed=allowed,
        direct_partition=direct_partition
    )


# ======================================================================
# DIREKTNA QISKIT PROVERA
# ======================================================================

def check_quantum_group(
    size,
    angle,
    measurement
):

    phases = np.linspace(
        -0.83,
        0.95,
        size,
        dtype=np.float64
    )

    masses = quantum_group_masses(
        phases[None, :],
        angle,
        measurement
    )[0]

    initial = np.zeros(
        DIM,
        dtype=np.complex128
    )

    initial[:size] = (
        1.0
        / math.sqrt(2.0 * size)
    )

    initial[4:4 + size] = (
        np.exp(1j * phases)
        / math.sqrt(2.0 * size)
    )

    basis = symmetric_basis(
        size
    )

    circuit = QuantumCircuit(
        QUBITS
    )

    circuit.append(
        UnitaryGate(basis),
        [0, 1]
    )

    circuit.p(
        -angle,
        2
    )

    circuit.x(0)
    circuit.x(1)

    circuit.mcp(
        angle,
        [0, 1],
        2
    )

    circuit.x(0)
    circuit.x(1)

    circuit.append(
        UnitaryGate(
            basis.conj().T
        ),
        [0, 1]
    )

    circuit.p(
        -math.pi / 2.0,
        2
    )

    circuit.h(2)

    state = Statevector(
        initial
    ).evolve(
        circuit
    )

    amplitudes = np.asarray(
        state.data,
        dtype=np.complex128
    )

    direct = size * (
        np.abs(
            amplitudes[:size]
        ) ** 2
        +
        measurement
        * np.abs(
            amplitudes[4:4 + size]
        ) ** 2
    )

    require(
        np.allclose(
            direct,
            masses,
            atol=1.0e-10,
            rtol=0.0
        ),
        "Grupne amplitude nisu dosledne Qiskit stanju."
    )

    # Provera preko nezavisnog analitickog
    # simetricnog i ortogonalnog moda.

    encoded = np.exp(
        1j * phases
    )

    symmetric = encoded.mean()

    mixed = (
        symmetric
        +
        np.exp(-1j * angle)
        * (encoded - symmetric)
    )

    analytic_zero = (
        1.0 - 1j * mixed
    ) / (
        2.0 * math.sqrt(size)
    )

    analytic_one = (
        1.0 + 1j * mixed
    ) / (
        2.0 * math.sqrt(size)
    )

    expected = size * (
        np.abs(analytic_zero) ** 2
        +
        measurement
        * np.abs(analytic_one) ** 2
    )

    require(
        np.allclose(
            expected,
            masses,
            atol=1.0e-9,
            rtol=0.0
        ),
        "Qiskit ne reprodukuje simetricni Ramanujan mod."
    )


# ======================================================================
# PROVERA INTERFERENCIJE ALTERNATIVNIH PREDSTAVLJANJA
# ======================================================================

def check_alternative_interference():

    phases = np.asarray(
        [
            [-0.90, 0.65],
            [0.20, -0.50],
            [0.83, 0.12],
        ],
        dtype=np.float64
    )

    without_mixing = quantum_group_masses(
        phases,
        0.0,
        0.65
    )

    with_mixing = quantum_group_masses(
        phases,
        math.pi / 2.0,
        0.65
    )

    difference = float(
        np.max(
            np.abs(
                without_mixing
                - with_mixing
            )
        )
    )

    require(
        difference > 1.0e-8,
        "Alternativna predstavljanja ne menjaju predikciju."
    )

    # Promena druge trojke mora uticati
    # na masu prve trojke iste grupe.

    altered = phases.copy()

    altered[0, 1] += 0.40

    changed = quantum_group_masses(
        altered,
        math.pi / 2.0,
        0.65
    )

    require(
        abs(
            changed[0, 0]
            - with_mixing[0, 0]
        ) > 1.0e-8,
        "Trojke iste grupe nisu kvantno povezane."
    )


# ======================================================================
# MALI KONTROLNI PROBLEM
# ======================================================================

def internal_draws():

    return np.asarray(
        [
            [0, 1, 2, 3, 5, 7, 9],
            [1, 2, 3, 4, 6, 8, 10],
            [0, 2, 4, 5, 6, 7, 10],
            [1, 3, 4, 5, 7, 8, 9],
            [0, 1, 2, 6, 7, 9, 10],
            [0, 2, 3, 4, 5, 8, 10],
            [1, 2, 4, 6, 7, 8, 9],
            [0, 1, 3, 5, 6, 9, 10],
            [0, 2, 3, 6, 7, 8, 10],
            [1, 2, 4, 5, 6, 8, 9],
            [0, 1, 3, 4, 7, 9, 10],
            [0, 2, 4, 5, 7, 8, 9],
        ],
        dtype=np.int16
    )


def check_small_problem():

    n = 11
    k = 7

    geometry = build_cube_geometry(
        n,
        k
    )

    draws = internal_draws()

    triple_ids = draw_triple_indices(
        draws,
        geometry
    )

    memory = RamanujanMemory(
        geometry,
        triple_ids
    )

    memory.advance(
        len(draws) - 1
    )

    evidence = memory.evidence(
        len(draws) - 1
    )

    parameters = PARAMETERS[3]

    masses = quantum_triple_masses(
        geometry,
        evidence,
        parameters
    )

    partition = exact_partition(
        masses,
        n,
        k
    )

    result = exact_global_map(
        geometry=geometry,
        masses=masses,
        partition=partition,
        max_run=4,
        block_size=11
    )

    brute_partition = 0.0
    brute_best = -math.inf

    brute_allowed = 0

    brute_marginals = np.zeros(
        n,
        dtype=np.float64
    )

    for indices in combinations(
        range(n),
        k
    ):

        score = combination_score(
            indices,
            masses,
            geometry
        )

        brute_partition += score

        brute_marginals[
            np.asarray(
                indices,
                dtype=np.int64
            )
        ] += score

        if longest_run(indices) <= MAX_RUN:

            brute_allowed += 1

            brute_best = max(
                brute_best,
                score
            )

    require(
        math.isclose(
            brute_partition,
            partition,
            rel_tol=1.0e-10,
            abs_tol=1.0e-8
        ),
        "Mala normalizacija nije tacna."
    )

    require(
        abs(
            brute_best - result.score
        ) < 1.0e-9,
        "Globalni maksimum nije tacan."
    )

    require(
        brute_allowed == result.allowed,
        "Pogresan broj dozvoljenih sedmorki."
    )

    marginals = exact_marginals(
        geometry,
        masses,
        partition,
        k
    )

    require(
        np.allclose(
            marginals,
            brute_marginals / brute_partition,
            atol=1.0e-9,
            rtol=0.0
        ),
        "Neispravne marginalne verovatnoce."
    )


# ======================================================================
# PROVERA HRONOLOGIJE MEMORIJE
# ======================================================================

def check_chronology():

    geometry = build_cube_geometry(
        11,
        7
    )

    draws = internal_draws()

    triple_ids = draw_triple_indices(
        draws,
        geometry
    )

    memory = RamanujanMemory(
        geometry,
        triple_ids
    )

    for t in range(
        1,
        len(draws)
    ):

        evidence = memory.evidence(
            t - 1
        )

        expected_global = np.zeros(
            geometry.total_triples,
            dtype=np.float64
        )

        expected_matched = np.zeros_like(
            expected_global
        )

        query = set(
            memory.groups[t - 1]
        )

        expected_matches = 0

        for target in range(
            1,
            t
        ):

            source = set(
                memory.groups[target - 1]
            )

            common = len(
                source.intersection(query)
            )

            expected_matches += common

            expected_global[
                triple_ids[target]
            ] += 1.0

            expected_matched[
                triple_ids[target]
            ] += common

        require(
            np.array_equal(
                expected_global,
                evidence.global_counts
            ),
            "Globalna memorija nije hronoloski dosledna."
        )

        require(
            np.array_equal(
                expected_matched,
                evidence.matched_counts
            ),
            "Grupna memorija nije hronoloski dosledna."
        )

        require(
            expected_matches == evidence.matches,
            "Neispravan broj istorijskih poklapanja."
        )

        memory.observe(t)


# ======================================================================
# GLAVNE INTERNE PROVERE
# ======================================================================

def run_internal_checks():

    require(
        1 ** 3 + 12 ** 3 == 1729,
        "Prvo predstavljanje broja 1729 nije ispravno."
    )

    require(
        9 ** 3 + 10 ** 3 == 1729,
        "Drugo predstavljanje broja 1729 nije ispravno."
    )

    require(
        TOTAL == 15380937,
        "Pogresan broj Loto kombinacija."
    )

    require(
        TOTAL_TRIPLES == 9139,
        "Pogresan broj trojki."
    )

    require(
        TRIPLES_PER_DRAW == 35,
        "Sedmorka mora imati 35 trojki."
    )

    require(
        TOTAL_TRIPLES * COMPLETIONS
        == TOTAL * TRIPLES_PER_DRAW,
        "Neispravan kombinatorni identitet."
    )

    require(
        len(FILES) == 3,
        "Potrebna su tri CSV fajla."
    )

    require(
        len(set(FILES)) == 3,
        "CSV putanje nisu jedinstvene."
    )

    require(
        len(PARAMETERS) > 0,
        "Nema parametara za validaciju."
    )

    for parameters in PARAMETERS:

        require(
            parameters.transition_weight > 0.0,
            "Neispravna jacina istorijske memorije."
        )

        require(
            0.0 < parameters.measurement < 1.0,
            "Neispravan parametar merenja."
        )

        require(
            math.isfinite(parameters.encoding_angle)
            and math.isfinite(parameters.mixing_angle),
            "Neispravan kvantni ugao."
        )

    for size in (
        1,
        2,
        3,
        4
    ):

        check_quantum_group(
            size,
            math.pi / 3.0,
            0.70
        )

    check_alternative_interference()

    check_chronology()

    check_small_problem()


# ======================================================================
# REZULTAT PO CSV FAJLU
# ======================================================================

@dataclass
class PredictionResult:

    path: Path

    validation_nll: float
    test_nll: float

    numbers: tuple

    probability: float

    parameters: Parameters

    triple_masses: np.ndarray

    marginals: np.ndarray

    partition: float

    matches: int

    transitions: int

    visited: int
    allowed: int


# ======================================================================
# OBRADA JEDNOG CSV FAJLA
# ======================================================================

def process_file(
    path,
    geometry
):

    draws = load_csv(
        path
    )

    count = len(draws)

    triple_ids = draw_triple_indices(
        draws,
        geometry
    )

    train_end = int(
        count * TRAIN_RATIO
    )

    valid_end = int(
        count
        * (TRAIN_RATIO + VALID_RATIO)
    )

    require(
        2 <= train_end < valid_end < count,
        "Neispravne hronoloske granice."
    )

    # --------------------------------------------------------------
    # 1. HRONOLOSKA VALIDACIJA
    # --------------------------------------------------------------

    selection = chronological_validation(
        geometry=geometry,
        triple_ids=triple_ids,
        train_end=train_end,
        valid_end=valid_end
    )

    # --------------------------------------------------------------
    # 2. NEZAVISNI HRONOLOSKI TEST
    # --------------------------------------------------------------

    test_nll, memory = chronological_test(
        geometry=geometry,
        triple_ids=triple_ids,
        parameters=selection.parameters,
        valid_end=valid_end
    )

    require(
        memory.transitions == count - 1,
        "Zavrsni model nema celu istoriju tranzicija."
    )

    # --------------------------------------------------------------
    # 3. NEXT KVANTNA MEMORIJA
    # --------------------------------------------------------------

    evidence = memory.evidence(
        count - 1
    )

    masses = quantum_triple_masses(
        geometry=geometry,
        evidence=evidence,
        parameters=selection.parameters
    )

    require(
        len(masses) == TOTAL_TRIPLES,
        "Nisu obradjene sve trojke."
    )

    # --------------------------------------------------------------
    # 4. TACNA NORMALIZACIJA
    # --------------------------------------------------------------

    partition = exact_partition(
        masses,
        N,
        K
    )

    marginals = exact_marginals(
        geometry,
        masses,
        partition,
        K
    )

    # --------------------------------------------------------------
    # 5. EXACT GLOBAL MAP
    # --------------------------------------------------------------

    result = exact_global_map(
        geometry=geometry,
        masses=masses,
        partition=partition,
        max_run=MAX_RUN,
        block_size=MAP_BLOCK
    )

    require(
        result.visited == TOTAL,
        "Nisu pregledane sve sedmorke."
    )

    require(
        0 < result.allowed <= TOTAL,
        "Neispravan broj dozvoljenih kombinacija."
    )

    numbers = tuple(
        int(x) + 1
        for x in result.indices
    )

    require(
        len(numbers) == K,
        "NEXT nema sedam brojeva."
    )

    require(
        len(set(numbers)) == K,
        "NEXT sadrzi duplikate."
    )

    require(
        min(numbers) >= 1
        and max(numbers) <= N,
        "NEXT je izvan intervala 1-39."
    )

    require(
        longest_run(numbers) <= MAX_RUN,
        "NEXT sadrzi vise od cetiri uzastopna broja."
    )

    return PredictionResult(
        path=path,
        validation_nll=selection.validation_nll,
        test_nll=test_nll,
        numbers=numbers,
        probability=result.probability,
        parameters=selection.parameters,
        triple_masses=masses.copy(),
        marginals=marginals.copy(),
        partition=partition,
        matches=evidence.matches,
        transitions=memory.transitions,
        visited=result.visited,
        allowed=result.allowed
    )


# ======================================================================
# PROVERA ISTIH NEXT REZULTATA
# ======================================================================

def check_duplicate_predictions(results):

    for first, second in combinations(
        results,
        2
    ):

        if first.numbers != second.numbers:
            continue

        print()
        print("PROVERA ISTOG NEXT REZULTATA")
        print(first.path.name)
        print(second.path.name)

        a = (
            first.triple_masses
            / first.triple_masses.sum()
        )

        b = (
            second.triple_masses
            / second.triple_masses.sum()
        )

        triple_difference = float(
            np.max(
                np.abs(a - b)
            )
        )

        marginal_difference = float(
            np.max(
                np.abs(
                    first.marginals
                    - second.marginals
                )
            )
        )

        map_difference = abs(
            first.probability
            - second.probability
        )

        if (
            marginal_difference > 1.0e-10
            or map_difference > 1.0e-15
        ):

            print(
                "Razlicite kvantne raspodele imaju isti MAP."
            )

        elif triple_difference < 1.0e-13:

            print(
                "Kvantne mase trojki su numericki iste."
            )

            print(
                "Potrebna je provera degeneracije."
            )

        else:

            print(
                "Razlicite mase trojki daju isti NEXT."
            )

        if DETAILS:

            print(
                f"Razlika trojki  | {triple_difference:.12e}"
            )

            print(
                f"Razlika margina | {marginal_difference:.12e}"
            )

            print(
                f"Razlika MAP P   | {map_difference:.12e}"
            )


# ======================================================================
# ISPIS
# ======================================================================

def print_header():

    print(LINE)
    print("Quantum Hardy Ramanujan V1")
    print("Taxicab Geometry | Equal Sums of Three Cubes")
    print("Qiskit 3 Qubits | Coherent Representation Interference")
    print("9139 Triples | 743 Multiple Groups | Exact Global MAP")
    print(LINE)


def print_result(result):

    print()

    print(result.path.name)

    print(
        f"VALIDACIJA | NLL {result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL {result.test_nll:.8f}"
    )

    print(
        f"NEXT       | {format_numbers(result.numbers)}"
    )

    if DETAILS:

        print(
            f"MAP P      | {result.probability:.12e}"
        )

        print(
            f"TRANZICIJE | {result.transitions}"
        )

        print(
            f"POKLAPANJA | {result.matches}"
        )

        print(
            f"PARTITION  | {result.partition:.12e}"
        )

        print(
            f"PREGLEDANO | {result.visited}"
        )

        print(
            f"DOZVOLJENO | {result.allowed}"
        )

        print(
            f"PARAMETRI  | {result.parameters}"
        )


# ======================================================================
# MAIN
# ======================================================================

def main():

    print_header()

    run_internal_checks()

    geometry = build_cube_geometry(
        N,
        K
    )

    results = []

    for path in FILES:

        result = process_file(
            path,
            geometry
        )

        print_result(
            result
        )

        results.append(
            result
        )

    require(
        len(results) == 3,
        "Nisu obradjena sva tri CSV fajla."
    )

    check_duplicate_predictions(
        results
    )

    print()
    print(LINE)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Hardy Ramanujan V1
Taxicab Geometry | Equal Sums of Three Cubes
Qiskit 3 Qubits | Coherent Representation Interference
9139 Triples | 743 Multiple Groups | Exact Global MAP
==================================================================

loto7_4744_k103.csv
VALIDACIJA | NLL 16.54617889
TEST       | NLL 16.54870802
NEXT       | 03 05 09 10 24 27 36

loto7_4744_k103_loto_2994.csv
VALIDACIJA | NLL 16.54703781
TEST       | NLL 16.54751720
NEXT       | 04 12 25 27 29 30 32

loto7_4744_k103_loto_plus_1750.csv
VALIDACIJA | NLL 16.54743636
TEST       | NLL 16.54682951
NEXT       | 07 09 15 16 17 34 36

==================================================================
"""



"""
Osnovna ideja je fenomen broja 1729.
1729=1^3+12^3=9^3+10^3

Proverio sam matematički prostor Loto 7/39.
Struktura	Rezultat
Ukupno parova	741
Parovi sa zajedničkim zbirom kubova	18
Ukupno trojki	9.139
Trojke sa zajedničkim zbirom kubova	1.554
Različiti višestruko predstavljeni zbirovi trojki	743
Trojke su posebno interesantne. Svaka sedmorka sadrži 35 trojki.

Za NEXT:
- Grupisanje trojki prema jednakim zbirovima kubova.
- Kvantnu superpoziciju različitih predstavljanja istog zbira.
- Qiskit interferenciju između alternativnih predstavljanja.
- Adaptivnu kvantnu memoriju istorijskih prelaza između grupa.
- Zajedničku raspodelu sedmorki i Exact Global MAP.


Proveravam pravila i kako da svih 35 trojki učestvuje u oceni sedmorke, uključujući one čiji zbir kubova ima samo jedno predstavljanje.


- Hardy-Ramanujan identitet i višestruka predstavljanja zbirova kubova.
- Svih 9.139 trojki i 743 grupe alternativnih predstavljanja.
- Adaptivna memorija istorijskih prelaza između grupa.
- Qiskit 3 kubita sa koherentnom interferencijom.
- Svih 35 trojki učestvuje u ocenjivanju sedmorke.
- Exact Global MAP svih 15.380.937 kombinacija.

Nema klasičnog ML regresora. Qiskit amplitude direktno određuju prediktivne mase trojki.


Posebnost ovog modela je što promena istorijske memorije jedne trojke može promeniti prediktivnu masu druge trojke sa istim zbirom kubova, preko kvantne interferencije.

Ugrađene su provere:
- Hardy-Ramanujan identiteta i svih grupa kubova.
- Qiskit amplituda i simetričnog moda.
- Interferencije alternativnih predstavljanja.
- Hronologije istorijskih prelaza.
- Dve nezavisne normalizacije raspodele.
- Globalnog maksimuma na kontrolnom problemu.

Istorijski prelazi se evidentiraju klasično, dok Qiskit operatori neposredno određuju prediktivne mase. 
Primena zbirova kubova na NEXT je eksperimentalna.
"""
