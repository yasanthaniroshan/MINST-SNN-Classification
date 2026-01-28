import os

class STDPConfig:
    A_PLUS: float = 0.01
    A_MINUS: float = 0.012
    TAU_PRE: float = 10.0
    TAU_POST: float = 10.0

class HyperParameters:
    MEMBRANE_POTENTIAL_THRESHOLD: float = 10.0
    TARGET_SUM_RATIO: float = 0.1
    REFRACTORY_STEP_SIZE: int = 5
    BATCH_SIZE: int = 1

class BaseConfig:
    EPOCHS: int = 6
    TIME_STEPS: int = 100
    INPUT_SIZE: int = 784
    OUTPUT_SIZE: int = 20
    NUM_CLASSES: int = 10
    STDPConfigs: STDPConfig = STDPConfig()
    HyperParams: HyperParameters = HyperParameters()


BASE_PATH:os.PathLike = os.getcwd()
