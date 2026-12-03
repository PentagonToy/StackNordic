"""Operations shared by result handles that point to native datasets."""

from pathlib import Path


class DatasetOperations:
    """Run dataset operations using the handle's output directory."""

    __slots__ = ()
    output_dir: Path

    def downsample(self, **kwargs):
        """Downsample this dataset with a declared filtering contract."""

        from .downsample import downsample

        return downsample(dataset_dir=self.output_dir, **kwargs)

    def compute(self, **kwargs):
        """Compute and persist declared fields in this dataset."""

        from .compute import compute

        return compute(dataset_dir=self.output_dir, **kwargs)

    def postprocess(self, **kwargs):
        """Materialize supported operations in this Cartesian dataset."""

        from .postprocess import postprocess

        return postprocess(dataset_dir=self.output_dir, **kwargs)
