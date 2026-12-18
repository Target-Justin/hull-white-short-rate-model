from config import RUN_VASICEK, RUN_HULL_WHITE, RUN_ESTIMATION, RUN_VALIDATION, RUN_DIAGNOSTICS
from src.vasicek.run_vasicek import run_vasicek
from src.hull_white.run_hull_white import run_hull_white
from src.estimation.run_estimation import run_estimation
from src.estimation.run_validation import run_validation
from src.estimation.run_diagnostics import run_diagnostics


if __name__ == "__main__":
    if RUN_VASICEK:
        run_vasicek()
    if RUN_HULL_WHITE:
        run_hull_white()
    if RUN_ESTIMATION:
        run_estimation()
    if RUN_VALIDATION:
        run_validation()
    if RUN_DIAGNOSTICS:
        run_diagnostics()