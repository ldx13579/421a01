class Config:
    IMAGE_SIZE = 256
    BATCH_SIZE = 8
    EPOCHS = 100
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-5
    
    L_CHANNEL_MIN = 0.0
    L_CHANNEL_MAX = 100.0
    AB_CHANNEL_MIN = -128.0
    AB_CHANNEL_MAX = 127.0
    
    DATA_TRAIN_DIR = "data/train"
    DATA_VAL_DIR = "data/val"
    DATA_TEST_DIR = "data/test"
    
    MODEL_SAVE_DIR = "models"
    RESULTS_DIR = "results"
    
    DEVICE = "cuda"
    RANDOM_SEED = 42
