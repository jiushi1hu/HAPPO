"""Compare version-4 inference sources while retaining full training provenance."""


def validate_replay_sources(saved, current):
    # Defaults are superseded by serialized effective settings. Training entry
    # points, plotting and training-only summaries do not run in frozen replay.
    ignored_prefixes = ('examples/', 'harl/configs/', 'harl/runners/')
    ignored_files = {'harl/envs/cascade_reservoir/learning_signal.py',
                     'harl/envs/cascade_reservoir/diagnostics.py'}
    checkpoint = 'harl/envs/cascade_reservoir/checkpoint.py'
    validator = 'harl/common/replay_provenance.py'
    # This reviewed v4 migration changes loader validation and report labels.
    # Restrict the exception to these two revisions, including the direction.
    migrated = (saved.get(checkpoint) == '4e498215b898c6452ea14453076ad1ecaa0f972f159e6b69accb86b006b82151'
                and current.get(checkpoint) == 'f39b6696c0b46e81eff98b1132fd3f426072f1c9d8da366d97892e46666d7fb0'
                and validator not in saved)
    if migrated:
        ignored_files.update((checkpoint, validator))
        # The default mode changed; frozen layouts come from checkpoint metadata.
        advantages = 'harl/common/advantages.py'
        if (saved.get(advantages) == '8241a5e2ab8c8298cfdd398f1cedd49ccf961e02d202af8646ecb461290336d2'
                and current.get(advantages) == '9796b6edae13d9a4b3833338f8503b2427d4e8a300df65d8834d3d7865f6d5de'):
            ignored_files.add(advantages)
    changes = sorted(path for path in saved.keys() | current.keys()
                     if saved.get(path) != current.get(path)
                     and not path.startswith(ignored_prefixes) and path not in ignored_files)
    if changes:
        raise ValueError('Checkpoint replay source mismatch: '+', '.join(changes))
