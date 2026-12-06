import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


# ==================================================
# 1. VARIABEL INPUT DURASI
# ==================================================

mata = ctrl.Antecedent(np.arange(0, 5.01, 0.01), 'mata')
menguap = ctrl.Antecedent(np.arange(0, 5.01, 0.01), 'menguap')
kepala = ctrl.Antecedent(np.arange(0, 5.01, 0.01), 'kepala')


# ==================================================
# 2. VARIABEL INPUT SENSOR
# ==================================================

ear = ctrl.Antecedent(
    np.arange(0, 0.501, 0.001), 'ear'
)

mar = ctrl.Antecedent(
    np.arange(0, 1.201, 0.001), 'mar'
)

head_pitch = ctrl.Antecedent(
    np.arange(0, 60.1, 0.1), 'head_pitch'
)


# ==================================================
# 3. VARIABEL OUTPUT
# ==================================================

kantuk = ctrl.Consequent(
    np.arange(0, 100.1, 0.1), 'kantuk'
)


# ==================================================
# 4. HIMPUNAN FUZZY DURASI
# ==================================================

for variabel in (mata, menguap, kepala):

    variabel['singkat'] = fuzz.trimf(
        variabel.universe, [0, 0, 1.2]
    )

    variabel['sedang'] = fuzz.trimf(
        variabel.universe, [0.5, 2, 3.5]
    )

    variabel['lama'] = fuzz.trimf(
        variabel.universe, [2.5, 5, 5]
    )


# ==================================================
# 5. HIMPUNAN FUZZY EAR
# ==================================================

ear['tertutup'] = fuzz.trapmf(
    ear.universe, [0.00, 0.00, 0.15, 0.21]
)

ear['setengah_terbuka'] = fuzz.trimf(
    ear.universe, [0.15, 0.23, 0.31]
)

ear['terbuka'] = fuzz.trapmf(
    ear.universe, [0.25, 0.32, 0.50, 0.50]
)


# ==================================================
# 6. HIMPUNAN FUZZY MAR
# ==================================================

mar['tidak_menguap'] = fuzz.trapmf(
    mar.universe, [0.00, 0.00, 0.20, 0.35]
)

mar['sedang'] = fuzz.trimf(
    mar.universe, [0.20, 0.45, 0.70]
)

mar['menguap_lebar'] = fuzz.trapmf(
    mar.universe, [0.55, 0.70, 1.20, 1.20]
)


# ==================================================
# 7. HIMPUNAN FUZZY HEAD PITCH
# ==================================================

head_pitch['tegak'] = fuzz.trapmf(
    head_pitch.universe, [0, 0, 5, 12]
)

head_pitch['sedikit_menunduk'] = fuzz.trimf(
    head_pitch.universe, [8, 17, 26]
)

head_pitch['menunduk'] = fuzz.trapmf(
    head_pitch.universe, [20, 30, 60, 60]
)


# ==================================================
# 8. HIMPUNAN FUZZY OUTPUT
# ==================================================

kantuk['rendah'] = fuzz.trimf(
    kantuk.universe, [0, 0, 40]
)

kantuk['sedang'] = fuzz.trimf(
    kantuk.universe, [25, 50, 75]
)

kantuk['tinggi'] = fuzz.trimf(
    kantuk.universe, [60, 100, 100]
)


# ==================================================
# 9. 13 ATURAN FUZZY MAMDANI LAMA
# ==================================================

aturan = [

    ctrl.Rule(
        mata['singkat'] & menguap['singkat'] & kepala['singkat'],
        kantuk['rendah']
    ),

    ctrl.Rule(
        mata['sedang'] & menguap['singkat'] & kepala['singkat'],
        kantuk['sedang']
    ),

    ctrl.Rule(
        mata['singkat'] & menguap['sedang'] & kepala['singkat'],
        kantuk['sedang']
    ),

    ctrl.Rule(
        mata['singkat'] & menguap['singkat'] & kepala['sedang'],
        kantuk['sedang']
    ),

    ctrl.Rule(
        mata['sedang'] & menguap['sedang'] & kepala['singkat'],
        kantuk['sedang']
    ),

    ctrl.Rule(
        mata['sedang'] & menguap['singkat'] & kepala['sedang'],
        kantuk['sedang']
    ),

    ctrl.Rule(
        mata['singkat'] & menguap['sedang'] & kepala['sedang'],
        kantuk['tinggi']
    ),

    ctrl.Rule(
        mata['lama'],
        kantuk['tinggi']
    ),

    ctrl.Rule(
        menguap['lama'],
        kantuk['tinggi']
    ),

    ctrl.Rule(
        kepala['lama'],
        kantuk['tinggi']
    ),

    ctrl.Rule(
        mata['sedang'] & menguap['sedang'],
        kantuk['tinggi']
    ),

    ctrl.Rule(
        mata['sedang'] & kepala['sedang'],
        kantuk['tinggi']
    ),

    ctrl.Rule(
        menguap['sedang'] & kepala['sedang'],
        kantuk['tinggi']
    ),


    # ==================================================
    # 10. ATURAN TAMBAHAN EAR
    # ==================================================

    ctrl.Rule(
        ear['tertutup'] & mata['sedang'],
        kantuk['tinggi']
    ),

    ctrl.Rule(
        ear['setengah_terbuka'] & mata['sedang'],
        kantuk['sedang']
    ),


    # ==================================================
    # 11. ATURAN TAMBAHAN MAR
    # ==================================================

    ctrl.Rule(
        mar['menguap_lebar'],
        kantuk['sedang']
    ),

    ctrl.Rule(
        mar['menguap_lebar'] & menguap['sedang'],
        kantuk['tinggi']
    ),


    # ==================================================
    # 12. ATURAN TAMBAHAN HEAD PITCH
    # ==================================================

    ctrl.Rule(
        head_pitch['sedikit_menunduk'] & kepala['sedang'],
        kantuk['sedang']
    ),

    ctrl.Rule(
        head_pitch['menunduk'] & kepala['sedang'],
        kantuk['tinggi']
    ),


    # ==================================================
    # 13. ATURAN KOMBINASI SENSOR
    # ==================================================

    ctrl.Rule(
        head_pitch['menunduk'] & ear['tertutup'],
        kantuk['tinggi']
    ),

    ctrl.Rule(
        ear['terbuka'] &
        mar['tidak_menguap'] &
        head_pitch['tegak'],
        kantuk['rendah']
    )
]


# ==================================================
# 14. SISTEM FUZZY MAMDANI
# ==================================================

sistem = ctrl.ControlSystem(aturan)


# ==================================================
# 15. PERHITUNGAN KANTUK
# ==================================================

def hitung_kantuk(
    durasi_mata,
    durasi_menguap,
    durasi_kepala,
    nilai_ear,
    nilai_mar,
    sudut_tunduk
):

    simulasi = ctrl.ControlSystemSimulation(sistem)

    # Input durasi
    simulasi.input['mata'] = np.clip(
        durasi_mata, 0, 5
    )

    simulasi.input['menguap'] = np.clip(
        durasi_menguap, 0, 5
    )

    simulasi.input['kepala'] = np.clip(
        durasi_kepala, 0, 5
    )

    # Input EAR
    simulasi.input['ear'] = np.clip(
        nilai_ear, 0, 0.50
    )

    # Input MAR
    simulasi.input['mar'] = np.clip(
        nilai_mar, 0, 1.20
    )

    # Input Head Pitch
    simulasi.input['head_pitch'] = np.clip(
        sudut_tunduk, 0, 60
    )

    simulasi.compute()

    return round(
        float(simulasi.output['kantuk']), 2
    )


# ==================================================
# 16. STATUS KANTUK
# ==================================================

def status_kantuk(nilai):

    if nilai < 35:
        return 'NORMAL'

    elif nilai < 65:
        return 'WASPADA'

    return 'KANTUK TINGGI'