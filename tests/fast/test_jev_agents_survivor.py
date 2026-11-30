import pytest
from jev_agents_fixtures import (
	make_board,
	make_body,
	make_terrain,
	make_view,
	mate,
	moves,
	npc,
	ration,
)

from jev_agents import rules as R
from llm_harness.perception import Option


@pytest.fixture
def board():
	b = make_board(make_terrain({(10, 14): R.FOLIAGE, (14, 10): R.WATER}))
	yield b
	b.close()


def views(ada_view, bram_view=None):
	return {"ada": ada_view, "bram": bram_view or make_view(make_body(2, 3, 3))}


def ids(opts):
	return [o["id"] for o in opts]


def test_options_keep_jevler_shape(board):
	board.observe(1, views(make_view(make_body(food=50, water=50))))
	ada = board.by_id("ada")
	opts = ada.valid_options()
	assert opts
	for o in opts:
		assert {"id", "type", "target", "desc", "dist"} <= set(o)
	assert {"forage_food", "drink_water", "go_to_bram"} <= set(ids(opts))


def test_forage_walks_onto_the_bushes(board):
	board.observe(1, views(make_view(make_body(food=40))))
	ada = board.by_id("ada")
	forage = next(o for o in ada.valid_options() if o["id"] == "forage_food")
	assert "4t E" in forage["desc"]
	ada.apply_option(forage)
	assert ada.next_action() == {"Move": {"Direction": R.DIRECTIONS.index("east")}}


def test_drinking_stops_next_to_the_water(board):
	board.observe(1, views(make_view(make_body(row=13, col=10, water=30))))
	ada = board.by_id("ada")
	drink = next(o for o in ada.valid_options() if o["id"] == "drink_water")
	ada.apply_option(drink)
	assert ada.next_action() == {}  # already next to the water: the game refills it
	assert ada.action  # still waiting for the refill


def test_attack_in_reach_uses_the_target_index(board):
	foe = npc(50, 4, 10, 12)
	legal = (*moves(), Option("attack:4:melee", "Attack", {"Style": 0, "Target": 4}))
	board.observe(1, views(make_view(make_body(), beings=[foe], legal=legal)))
	ada = board.by_id("ada")
	attack = next(o for o in ada.valid_options() if o["type"] == "attack")
	assert "you hit 20, it hits 10" in attack["desc"]
	ada.apply_option(attack)
	assert ada.next_action() == {"Attack": {"Style": 0, "Target": 4}}


def test_attack_out_of_reach_closes_in(board):
	foe = npc(50, 4, 10, 18)
	board.observe(1, views(make_view(make_body(), beings=[foe])))
	ada = board.by_id("ada")
	ada.apply_option(next(o for o in ada.valid_options() if o["type"] == "attack"))
	assert ada.next_action() == {"Move": {"Direction": R.DIRECTIONS.index("east")}}


def test_a_won_fight_is_counted(board):
	foe = npc(50, 4, 10, 12)
	board.observe(1, views(make_view(make_body(), beings=[foe])))
	ada = board.by_id("ada")
	ada.apply_option(next(o for o in ada.valid_options() if o["type"] == "attack"))
	board.observe(2, views(make_view(make_body(gold=2))))
	assert ada.next_action() == {}
	assert ada.stats["kills"] == 1
	assert any("defeated the hostile" in line for line in ada.recent)


def test_protect_is_offered_when_a_teammate_is_threatened(board):
	bram_view = make_view(make_body(2, 10, 16), beings=[npc(60, 1, 10, 18)])
	board.observe(1, views(make_view(make_body()), bram_view))
	assert "protect_bram" in ids(board.by_id("ada").valid_options())


def test_give_waits_for_the_mask_then_gives(board):
	far = views(make_view(make_body(), inventory=[ration()]), make_view(make_body(2, 10, 20)))
	board.observe(1, far)
	ada = board.by_id("ada")
	give = next(o for o in ada.valid_options() if o["id"] == "give_ration_1_bram")
	ada.apply_option(give)
	assert ada.next_action() == {"Move": {"Direction": R.DIRECTIONS.index("east")}}
	legal = (*moves(), Option("give:0:3", "Give", {"InventoryItem": 0, "Target": 3}))
	near = make_view(make_body(), inventory=[ration()], beings=[mate(2, 3, 10, 13)], legal=legal)
	board.observe(2, views(near, make_view(make_body(2, 10, 13))))
	assert ada.next_action() == {"Give": {"InventoryItem": 0, "Target": 3}}
	assert ada.stats["gifts"] == 1


def test_help_request_reaches_teammates_and_can_be_declined(board):
	foe = npc(50, 4, 10, 12)
	board.observe(1, views(make_view(make_body(), beings=[foe]), make_view(make_body(2, 10, 16))))
	ada, bram = board.by_id("ada"), board.by_id("bram")
	ask = next(o for o in ada.valid_options() if o["type"] == "request_help")
	assert ask["id"] == "request_help_fight"
	ada.apply_option(ask)
	assert bram.current_menu() == "help"
	assert ids(bram.valid_options("help")) == ["help_ada", "decline_help"]
	bram.apply_option(bram.valid_options("help")[1])
	assert not bram.help_inbox
	assert any("declined Ada" in line for line in bram.recent)


def test_a_food_request_only_reaches_someone_with_food(board):
	board.observe(1, views(make_view(make_body(food=10)), make_view(make_body(2, 10, 16))))
	ada, bram = board.by_id("ada"), board.by_id("bram")
	ada.memory.clear()  # no known bushes
	board.post_help(ada, "food")
	assert not bram.help_inbox
	ada.my_request = None
	bram.observe(make_view(make_body(2, 10, 16), inventory=[ration()]))
	board.post_help(ada, "food")
	assert bram.help_inbox and bram.help_inbox[0]["need"] == "food"


def test_an_unreachable_place_is_skipped_for_a_while():
	walled = {(5, 5): R.FOLIAGE, (4, 5): R.STONE, (6, 5): R.STONE, (5, 4): R.STONE, (5, 6): R.STONE}
	b = make_board(make_terrain(walled))
	try:
		b.observe(1, views(make_view(make_body(row=8, col=8, food=40))))
		ada = b.by_id("ada")
		ada.apply_option(next(o for o in ada.valid_options() if o["id"] == "forage_food"))
		assert ada.next_action() == {}
		assert not ada.action
		assert "forage_food" not in ids(ada.valid_options())
	finally:
		b.close()


def test_true_danger_counts_hunger_and_hostiles(board):
	board.observe(1, views(make_view(make_body(food=10))))
	hungry = board.true_danger(board.by_id("ada"))
	assert hungry["expected_damage"] == R.STARVE_DAMAGE * 8
	board.observe(2, views(make_view(make_body(), beings=[npc(50, 4, 10, 12)])))
	fight = board.true_danger(board.by_id("ada"))
	assert fight["expected_damage"] == 10 * 10
	assert fight["score"] == 3.0


def test_a_dead_survivor_has_no_options(board):
	board.observe(1, views(make_view(make_body(alive=False, hp=0))))
	ada = board.by_id("ada")
	assert not ada.alive
	assert ada.valid_options() == []
	assert ada.stats["deaths"] == 1


def test_ammunition_is_not_swapped_back_and_forth(board):
	from jev_agents.view import Thing

	inv = [Thing(0, "runes", 1, 2, equipped=True), Thing(1, "whetstone", 1, 1)]
	board.observe(1, views(make_view(make_body(ammo="runes"), inventory=inv)))
	assert "equip_whetstone_1" not in ids(board.by_id("ada").valid_options())
	board.observe(2, views(make_view(make_body(ammo="runes", held="spear"), inventory=inv)))
	assert "equip_whetstone_1" in ids(board.by_id("ada").valid_options())  # fits the spear


def test_gear_the_game_will_not_let_you_use_is_not_offered(board):
	from jev_agents.view import Thing

	hat = Thing(0, "hat", 2)  # above the survivor's level: the Use mask leaves it out
	board.observe(1, views(make_view(make_body(), inventory=[hat], legal=moves())))
	assert "equip_hat_2" not in ids(board.by_id("ada").valid_options())
	board.observe(2, views(make_view(make_body(), inventory=[hat])))
	assert "equip_hat_2" in ids(board.by_id("ada").valid_options())


def test_a_fishing_spot_in_open_water_is_not_offered():
	lake = {(r, c): R.WATER for r in range(3, 10) for c in range(3, 10)}
	lake[(6, 6)] = R.FISH  # nothing walkable next to it
	b = make_board(make_terrain(lake))
	try:
		b.observe(1, views(make_view(make_body(row=11, col=6))))
		assert "harvest_fish" not in ids(b.by_id("ada").valid_options())
		b.terrain[9][6] = R.FISH  # on the shore: grass at (10, 6), within view
		b.observe(2, views(make_view(make_body(row=11, col=6))))
		assert "harvest_fish" in ids(b.by_id("ada").valid_options())
	finally:
		b.close()


def test_an_unreachable_patch_is_skipped_as_a_whole():
	walled = {(r, c): R.STONE for r in range(3, 9) for c in range(3, 9)}
	walled.update({(5, 5): R.ORE, (5, 6): R.ORE, (6, 5): R.ORE})
	b = make_board(make_terrain(walled))
	try:
		b.observe(1, views(make_view(make_body(row=12, col=12))))
		ada = b.by_id("ada")
		ada.apply_option(next(o for o in ada.valid_options() if o["id"] == "harvest_ore"))
		ada.next_action()
		assert "harvest_ore" not in ids(ada.valid_options())  # the whole vein, not one tile
	finally:
		b.close()


def test_a_spot_a_teammate_saw_used_up_is_forgotten(board):
	board.observe(1, views(make_view(make_body(food=40))))
	ada = board.by_id("ada")
	assert "forage_food" in ids(ada.valid_options())
	board.terrain[10][14] = R.SCRUB  # eaten; ada still remembers bushes there
	assert "forage_food" not in ids(ada.valid_options())
	assert (10, 14) not in ada.memory


def test_a_creature_with_no_path_is_not_offered_again(board):
	foe = npc(50, 4, 10, 18)
	board.observe(1, views(make_view(make_body(), beings=[foe])))
	ada = board.by_id("ada")
	assert "attack_n50" in ids(ada.valid_options())
	ada.unreachable[("npc", 50)] = board.tick  # the walk there just failed
	assert "attack_n50" not in ids(ada.valid_options())
	near = npc(50, 4, 10, 12)  # once it is within reach, it can be fought again
	board.observe(2, views(make_view(make_body(), beings=[near])))
	assert "attack_n50" in ids(ada.valid_options())
