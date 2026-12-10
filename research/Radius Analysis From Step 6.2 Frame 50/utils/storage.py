import h5py
import numpy as np


class StageWriter:
    """Buffered stage archive; every frame remains available for later plotting."""
    def __init__(self, path, identities):
        self.file = h5py.File(path, 'w')
        self.file.attrs['complete'] = False
        self.file.attrs['centers'] = '0=PO4 center of geometry; 1=all-lipid-bead center of mass'
        self.file.attrs['labels'] = '-1=undefined; 0=inner; 1=outer'
        self.file.attrs['units'] = 'positions/radii nm; time ps; local source frame index'
        self.file.create_dataset('identities', data=identities)
        self.buffer = []

    def append(self, arrays):
        self.buffer.append(arrays)
        if len(self.buffer) >= 32:
            self.flush()

    def flush(self):
        if not self.buffer:
            return
        for key in self.buffer[0]:
            values = np.stack([a[key] for a in self.buffer])
            if key not in self.file:
                self.file.create_dataset(key, shape=(0,)+values.shape[1:],
                                         maxshape=(None,)+values.shape[1:], dtype=values.dtype,
                                         chunks=(min(16, len(values)),)+values.shape[1:],
                                         compression='gzip', compression_opts=1, shuffle=True)
            dataset = self.file[key]
            start = len(dataset)
            dataset.resize(start+len(values), axis=0)
            dataset[start:] = values
        self.buffer = []
        self.file.flush()

    def close(self, complete=True):
        self.flush()
        self.file.attrs['complete'] = complete
        self.file.close()
