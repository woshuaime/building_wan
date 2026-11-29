"""The single-window representation registered for the repaired full-scale experiment."""
from experiments.pointcloud_vace.mesh_depth_full import geometry, network
from . import phase_codec, postprocess

NAME = "two-phase-planar-v1"
SUPPORTED = (NAME,)


def _require(name):
    if name != NAME:
        raise ValueError(f"Unsupported geometry representation {name}")


def prompt(name):
    _require(name)
    return (
        "A calibrated orbit around one static building. Red and green encode fine surface depth "
        "as cosine and sine. Blue encodes absolute depth and the building silhouette. "
        "Flat wall and roof surfaces meet along straight building edges.",
        network.DEFAULT_NEGATIVE_PROMPT,
    )


def encode(name, vae, depth_m, rig):
    _require(name)
    data = geometry.encode_depth(depth_m, rig)
    return network.encode_clip(vae, phase_codec.pack(data))


def decode(name, vae, latent, rig):
    _require(name)
    raw = network.decode_clip(vae, latent)
    return geometry.decode_depth(phase_codec.unpack(raw), rig)


def reconstruct(name, depth_m, rig):
    _require(name)
    vertices, faces = geometry.fuse_tsdf(depth_m, rig)
    vertices, faces = postprocess.regularize_mesh(vertices, faces, rig)
    if not len(faces):
        raise geometry.EmptyReconstruction("No TSDF zero crossing with sufficient observation")
    return vertices, faces
