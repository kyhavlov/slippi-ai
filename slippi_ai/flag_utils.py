import collections.abc
import enum
import dataclasses
from types import UnionType
import typing as tp

from absl import flags
from absl import logging
import fancyflags as ff
import tree

T = tp.TypeVar('T')

TYPE_TO_ITEM = {
    bool: ff.Boolean,
    int: ff.Integer,
    str: ff.String,
    float: ff.Float,
    list[str]: ff.StringList,
}

def maybe_undo_optional(t: type) -> type:
  if tp.get_origin(t) in (tp.Union, UnionType):
    args = tp.get_args(t)
    if len(args) == 2 and type(None) in args:
      return next(arg for arg in args if arg is not type(None))
  return t

def get_leaf_flag(field_type: type, default: tp.Any) -> tp.Optional[ff.Item]:
  field_type = maybe_undo_optional(field_type)
  item_constructor = TYPE_TO_ITEM.get(field_type)
  if item_constructor is not None:
    return item_constructor(default)

  origin = tp.get_origin(field_type)
  if origin in (list, tuple, collections.abc.Sequence):
    (elem_type, *rest) = tp.get_args(field_type)
    if rest not in ([], [Ellipsis]):
      logging.warning(f'Unsupported sequence field of type {field_type}')
      return None
    if elem_type in (int, float, str):
      default_seq = list(default or [])
      default_strings = [str(x) for x in default_seq]
      return ff.StringList(default_strings)

  if isinstance(field_type, type) and issubclass(field_type, enum.Enum):
    return ff.EnumClass(
        default=default,
        enum_class=field_type,
    )

  # TODO: also log path to unsupported field
  logging.warning(f'Unsupported field of type {field_type}')
  return None

def is_leaf(type_: type) -> bool:
  type_ = maybe_undo_optional(type_)
  origin = tp.get_origin(type_)

  # typing.Dict[...] returns a typing.GenericAlias, not an actual class, so
  # handle it before calling issubclass where it would otherwise crash.
  if origin is dict:
    return False

  if isinstance(type_, type):
    if issubclass(type_, dict) or dataclasses.is_dataclass(type_):
      return False
    return True

  # Generic aliases (e.g. typing.Any or typing.Dict without args) that reach
  # this branch are treated as leaves so callers attempt to emit a flag.
  return True

def get_flags_from_default(default) -> tp.Optional[tree.Structure[ff.Item]]:
  if isinstance(default, dict):
    result = {}
    for k, v in default.items():
      flag = get_flags_from_default(v)
      if flag is not None:
        result[k] = flag
    return result

  if dataclasses.is_dataclass(default):
    result = {}
    for field in dataclasses.fields(default):
      field_type = field.metadata.get('cli_type', field.type)
      if is_leaf(field_type):
        flag = get_leaf_flag(field_type, getattr(default, field.name))
        if flag is not None:
          result[field.name] = flag
      else:
        # An absent optional group inherits its checkpoint settings. Registering
        # nested defaults would silently apply an override on every launch.
        nested = getattr(default, field.name)
        if nested is not None:
          result[field.name] = get_flags_from_default(nested)
    return result

  field_type = type(default)
  return get_leaf_flag(field_type, default)


def _get_default(field: dataclasses.Field):
  if field.default_factory is not dataclasses.MISSING:
    return field.default_factory()
  if field.default is not dataclasses.MISSING:
    return field.default
  return None


def get_flags_from_dataclass(cls: type) -> tree.Structure[ff.Item]:
  if not dataclasses.is_dataclass(cls):
    raise TypeError(f'{cls} is not a dataclass')

  result = {}

  for field in dataclasses.fields(cls):
    field_type = field.metadata.get('cli_type', field.type)
    if dataclasses.is_dataclass(field_type):
      default = _get_default(field)
      result[field.name] = (get_flags_from_dataclass(field_type) if default is None
                            else get_flags_from_default(default))
    elif field_type is dict:
      result[field.name] = get_flags_from_default(_get_default(field))
    else:
      item = get_leaf_flag(field_type, _get_default(field))
      if item is not None:
        result[field.name] = item

  return result


def define_dict_from_dataclass(name: str, cls: type) -> flags.FlagHolder:
  # Note: calling this has the unfortunate property that the flags are
  # associated with the flag_utils.py module, not the module that calls this,
  # which makes them not show up in help messages unless you pass --helpfull.
  return ff.DEFINE_dict(name, **get_flags_from_dataclass(cls))


def dataclass_from_dict(cls: tp.Type[T], nest: dict) -> T:
  """Recursively construct a dataclass from a nested dict."""
  recursed = {}

  for field in dataclasses.fields(cls):
    if field.name not in nest:
      if field.default is not dataclasses.MISSING:
        value = field.default
      elif field.default_factory is not dataclasses.MISSING:
        value = field.default_factory()
      else:
        raise ValueError(f'No value specified for {cls.__name__}.{field.name}')
    else:
      value = nest[field.name]
      if dataclasses.is_dataclass(field.type):
        value = dataclass_from_dict(field.type, value)
      else:
        origin = tp.get_origin(field.type)
        if origin in (list, tuple, collections.abc.Sequence):
          elem_type = tp.get_args(field.type)[0]
          if isinstance(value, list):
            converter = {int: int, float: float, str: str}.get(elem_type, lambda x: x)
            value = [converter(v) for v in value]
          if origin is tuple:
            value = tuple(value)

    recursed[field.name] = value

  return cls(**recursed)

def override_dict(
    base: dict,
    overrides: flags.FlagHolder[dict],
    prefix: tp.Sequence[str],
) -> dict:
  """Override a base config value from another dictionary."""

  def maybe_update(path: tp.Sequence[str], base_value):
    key = '.'.join([overrides.name, *prefix, *path])
    flag = overrides._flagvalues[key]
    if flag.using_default_value:
      return base_value

    logging.info(f'Overriding from --{key}={flag.value}')
    return flag.value

  return tree.map_structure_with_path(maybe_update, base)
