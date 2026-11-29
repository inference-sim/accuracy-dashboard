"""The slug -> display-name map is read from the site's own script, in the shape the site has now and the one it had before."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import api  # noqa: E402

SLUGS = {"dsr1", "kimik2.5", "kimik2.6", "gptoss120b"}

# 2026-11: one entry per model, keyed by display name, listing the database slugs it covers
CURRENT = ('x={"DeepSeek-R1-0528":{dbKeys:["dsr1"],label:"DeepSeek R1 0528 671B",slug:"deepseek-r1"},'
           '"Kimi-K2.5":{dbKeys:["kimik2.5","kimik2.6","kimik2.7-code"],label:"Kimi K2.5"},'
           '"gpt-oss-120b":{dbKeys:["gptoss120b"],label:"gpt-oss"}};')
# before: a flat object literal of slug to display name
FLAT = 'y={dsr1:"DeepSeek-R1-0528","kimik2.5":"Kimi-K2.5",gptoss120b:"gpt-oss-120b"};'


def test_the_current_site_shape_names_every_slug_an_entry_covers():
    got = api.parse_display_map(CURRENT, SLUGS)
    assert got == {"dsr1": "DeepSeek-R1-0528", "kimik2.5": "Kimi-K2.5", "kimik2.6": "Kimi-K2.5", "gptoss120b": "gpt-oss-120b"}


def test_the_flat_shape_the_site_had_before_is_still_read():
    assert api.parse_display_map(FLAT, SLUGS) == {"dsr1": "DeepSeek-R1-0528", "kimik2.5": "Kimi-K2.5", "gptoss120b": "gpt-oss-120b"}


def test_a_script_that_names_none_of_the_slugs_gives_an_empty_map_which_the_caller_refuses():
    assert api.parse_display_map("z={a:1};", SLUGS) == {}
