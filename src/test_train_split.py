import pandas as pd
import os

# ============================================================
# MEMORY-SAFE TIME-BASED TRAIN / TEST SPLIT
# ============================================================

BASE = r"D:\Users\shahi\Deformation"

INPUT_FILE = os.path.join(
    BASE,
    "dataset",
    "final",
    "training_dataset.csv"
)

TRAIN_FILE = os.path.join(
    BASE,
    "dataset",
    "final",
    "train.csv"
)

TEST_FILE = os.path.join(
    BASE,
    "dataset",
    "final",
    "test.csv"
)

print("=" * 70)
print("MEMORY-SAFE TIME-BASED TRAIN / TEST SPLIT")
print("=" * 70)

# ============================================================
# DELETE OLD TRAIN/TEST FILES
# ============================================================

if os.path.exists(TRAIN_FILE):
    os.remove(TRAIN_FILE)

if os.path.exists(TEST_FILE):
    os.remove(TEST_FILE)

# ============================================================
# PROCESS CSV IN SMALL CHUNKS
# ============================================================

CHUNK_SIZE = 500_000

train_rows = 0
test_rows = 0

train_header = True
test_header = True

print("\nProcessing dataset in chunks...")
print("Chunk size:", CHUNK_SIZE)

for chunk_number, chunk in enumerate(
    pd.read_csv(
        INPUT_FILE,
        chunksize=CHUNK_SIZE
    ),
    start=1
):

    print(
        f"\nProcessing chunk {chunk_number}"
        f" | Rows: {len(chunk)}"
    )

    # Convert timestamp
    chunk["timestamp"] = pd.to_datetime(
        chunk["timestamp"]
    )

    # ========================================================
    # TRAIN = BEFORE 2021
    # TEST = 2021
    # ========================================================

    train_chunk = chunk[
        chunk["timestamp"] < pd.Timestamp("2021-01-01")
    ]

    test_chunk = chunk[
        chunk["timestamp"] >= pd.Timestamp("2021-01-01")
    ]

    # ========================================================
    # SAVE TRAIN CHUNK
    # ========================================================

    if not train_chunk.empty:

        train_chunk.to_csv(
            TRAIN_FILE,
            mode="w" if train_header else "a",
            header=train_header,
            index=False
        )

        train_header = False
        train_rows += len(train_chunk)

    # ========================================================
    # SAVE TEST CHUNK
    # ========================================================

    if not test_chunk.empty:

        test_chunk.to_csv(
            TEST_FILE,
            mode="w" if test_header else "a",
            header=test_header,
            index=False
        )

        test_header = False
        test_rows += len(test_chunk)

# ============================================================
# FINAL RESULTS
# ============================================================

print("\n")
print("=" * 70)
print("SPLIT COMPLETE")
print("=" * 70)

print("\nTraining rows:")
print(train_rows)

print("\nTesting rows:")
print(test_rows)

print("\nTraining file:")
print(TRAIN_FILE)

print("\nTesting file:")
print(TEST_FILE)

print("\nTime split:")
print("TRAIN: 2017-07-20 to 2020-12-31")
print("TEST : 2021-01-12 to 2021-12-13")

print("\nNo random splitting was used.")
print("This is a future/time-based prediction split.")

print("=" * 70)