"""Protocol renaming must preserve archived identities and seeded fault inputs."""
from torchsim.types import EPOCH_FAILURE_HASH_NAMESPACE, EPOCH_START_HASH_NAMESPACE, digest_of


def test_epoch_start_namespace_keeps_archived_identity() -> None:
    assert digest_of(EPOCH_START_HASH_NAMESPACE, 0, 1, (0, 1, 2, 3)) == 5934005690513744662


def test_epoch_failure_namespace_keeps_archived_schedule() -> None:
    assert digest_of(EPOCH_FAILURE_HASH_NAMESPACE, 1, 7) == 4104803923443460427
