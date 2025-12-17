import os
import pandas as pd
from sklearn.model_selection import train_test_split


class DataIngestion:
    def __init__(self, data_path: str, save_dir: str, test_size: float = 0.2, random_state: int = 42):
        self.data_path = data_path
        self.save_dir = save_dir
        self.test_size = test_size
        self.random_state = random_state

    def _resolve_path(self, path: str) -> str:
        """Resolve dataset path even if folder naming mismatch (notebook vs notebooks)."""
        if os.path.exists(path):
            return path

        # Try fixing common typo
        if "notebooks" in path:
            alt_path = path.replace("notebooks", "notebook")
            if os.path.exists(alt_path):
                return alt_path

        # Try prefixing with 'notebook/'
        alt_path = os.path.join("notebook", os.path.basename(path))
        if os.path.exists(alt_path):
            return alt_path

        raise FileNotFoundError(f"❌ Dataset not found at: {path}")

    def initiate_data_ingestion(self):
        """Performs train-test split and saves processed CSVs."""
        resolved_path = self._resolve_path(self.data_path)
        print(f"📂 Reading dataset: {resolved_path}")

        df = pd.read_csv(resolved_path)
        print(f"✅ Loaded dataset with shape: {df.shape}")

        # Train-test split
        train_df, test_df = train_test_split(
            df, test_size=self.test_size, random_state=self.random_state, shuffle=True
        )

        # Ensure save directory exists
        os.makedirs(self.save_dir, exist_ok=True)

        train_path = os.path.join(self.save_dir, "train.csv")
        test_path = os.path.join(self.save_dir, "test.csv")

        # Save split data
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)

        print(f"✅ Data ingestion completed successfully for {resolved_path}")
        print(f"   ├── Train saved at: {train_path}")
        print(f"   └── Test saved at: {test_path}")

        return train_path, test_path
