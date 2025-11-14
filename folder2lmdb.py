import os
import os.path as osp
from PIL import Image
import six
import lmdb
import msgpack
import pyarrow as pa
import torch
import torch.utils.data as data
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder


# =============================
# Helper dataset classes
# =============================

class ImageFolderLMDB(data.Dataset):
    def __init__(self, db_path, transform=None, target_transform=None):
        self.db_path = db_path
        self.env = lmdb.open(
            db_path,
            subdir=osp.isdir(db_path),
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )
        with self.env.begin(write=False) as txn:
            self.length = pa.deserialize(txn.get(b'__len__'))
            self.keys = pa.deserialize(txn.get(b'__keys__'))

        self.transform = transform
        self.target_transform = target_transform

    def __getitem__(self, index):
        with self.env.begin(write=False) as txn:
            byteflow = txn.get(self.keys[index])
        unpacked = pa.deserialize(byteflow)

        imgbuf, target = unpacked
        buf = six.BytesIO()
        buf.write(imgbuf)
        buf.seek(0)
        img = Image.open(buf).convert('RGB')

        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return self.length

    def __repr__(self):
        return f"{self.__class__.__name__} ({self.db_path})"


class ImageFolderLMDB_old(data.Dataset):
    def __init__(self, db_path, transform=None, target_transform=None):
        self.db_path = db_path
        self.env = lmdb.open(
            db_path,
            subdir=osp.isdir(db_path),
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )
        with self.env.begin(write=False) as txn:
            self.length = txn.stat()['entries'] - 1
            self.keys = msgpack.loads(txn.get(b'__keys__'))

        self.transform = transform
        self.target_transform = target_transform

    def __getitem__(self, index):
        with self.env.begin(write=False) as txn:
            byteflow = txn.get(self.keys[index])
        unpacked = msgpack.loads(byteflow)
        imgbuf = unpacked[0][b'data']
        buf = six.BytesIO()
        buf.write(imgbuf)
        buf.seek(0)
        img = Image.open(buf).convert('RGB')
        target = unpacked[1]

        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target

    def __len__(self):
        return self.length

    def __repr__(self):
        return f"{self.__class__.__name__} ({self.db_path})"


# =============================
# Helper functions
# =============================

def raw_reader(path):
    with open(path, 'rb') as f:
        return f.read()


import pickle
import pyarrow as pa

# --- Modern-safe serialization ---
def dumps_pyarrow(obj):
    """Serialize Python object to bytes, compatible with PyArrow ≥12."""
    try:
        # Works for older PyArrow versions (<12)
        return pa.serialize(obj).to_buffer()
    except AttributeError:
        # PyArrow >=12: use IPC stream writer
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, pa.schema([("data", pa.binary())])) as writer:
            # Serialize with pickle and wrap into Arrow binary
            writer.write_batch(pa.record_batch([pa.array([pickle.dumps(obj)])], names=["data"]))
        return sink.getvalue()

def loads_pyarrow(buf):
    """Deserialize Python object from bytes, compatible with PyArrow ≥12."""
    try:
        # Works for older PyArrow versions (<12)
        return pa.deserialize(buf)
    except AttributeError:
        # PyArrow ≥12: read back our serialized binary and unpickle
        reader = pa.ipc.open_stream(pa.py_buffer(buf))
        batch = reader.read_next_batch()
        pickled = batch.column(0)[0].as_buffer().to_pybytes()
        return pickle.loads(pickled)



def identity_collate(batch):
    """Used instead of a lambda to avoid multiprocessing pickle errors."""
    return batch


# =============================
# Main conversion function
# =============================

def folder2lmdb(dpath, name="train", write_frequency=5000, num_workers=16):
    directory = osp.expanduser(osp.join(dpath, name))
    print(f"Loading dataset from {directory}")

    if not osp.exists(directory):
        raise FileNotFoundError(f"Dataset folder not found: {directory}")

    dataset = ImageFolder(directory, loader=raw_reader)
    data_loader = DataLoader(dataset, num_workers=num_workers, collate_fn=identity_collate)

    lmdb_path = osp.join(dpath, f"{name}.lmdb")
    isdir = os.path.isdir(lmdb_path)
    print(f"Generate LMDB to {lmdb_path}")

    db = lmdb.open(
        lmdb_path,
        subdir=isdir,
        map_size=1099511627776 * 2,
        readonly=False,
        meminit=False,
        map_async=True,
    )

    print(len(dataset), len(data_loader))
    txn = db.begin(write=True)

    for idx, data in enumerate(data_loader):
        image, label = data[0]
        txn.put(u"{}".format(idx).encode("ascii"), dumps_pyarrow((image, label)))
        if idx % write_frequency == 0:
            print(f"[{idx}/{len(data_loader)}]")
            txn.commit()
            txn = db.begin(write=True)

    # finalize
    txn.commit()
    keys = [u"{}".format(k).encode("ascii") for k in range(idx + 1)]
    with db.begin(write=True) as txn:
        txn.put(b"__keys__", dumps_pyarrow(keys))
        txn.put(b"__len__", dumps_pyarrow(len(keys)))

    print("Flushing database ...")
    db.sync()
    db.close()


# =============================
# Script entry point
# =============================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("-f", "--folder", type=str)
    parser.add_argument("-s", "--split", type=str, default="val")
    parser.add_argument("--out", type=str, default=".")
    parser.add_argument("-p", "--procs", type=int, default=20)
    args = parser.parse_args()

    folder2lmdb(args.folder, num_workers=args.procs, name=args.split)