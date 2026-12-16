from config import RUN_VASICEK, RUN_HULL_WHITE, RUN_ESTIMATION
from src.vasicek.run_vasicek import run_vasicek
from src.hull_white.run_hull_white import run_hull_white
from src.hull_white.run_estimation import run_estimation


if __name__ == "__main__":
    if RUN_VASICEK:
        run_vasicek()
    if RUN_HULL_WHITE:
        run_hull_white()
    if RUN_ESTIMATION:
        run_estimation()