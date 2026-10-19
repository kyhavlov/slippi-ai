import argparse

from slippi_ai.jax import checkpoint_conversion


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('source')
  parser.add_argument('output')
  parser.add_argument('--policy-only', action='store_true',
                      help='Export only the JAX policy and inference metadata.')
  parser.add_argument(
      '--learner-param-dtype',
      choices=('float32',),
      default='float32',
  )
  args = parser.parse_args()

  checkpoint_conversion.convert_file(
      args.source,
      args.output,
      learner_param_dtype=args.learner_param_dtype,
      policy_only=args.policy_only,
  )


if __name__ == '__main__':
  main()
