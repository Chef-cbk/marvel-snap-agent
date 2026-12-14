from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Literal

from src.core.state import CardPlayRestriction


@dataclass(frozen=True)
class Effect:
    timing: str
    kind: str
    summary: str
    amount: int = 0
    limit: int = 0


@dataclass(frozen=True)
class Subject:
    name: str
    effect: Effect
    token_id: str | None = None
    tokens_each_lane: bool = False


# Dino Tempo. Current Cost and Power come from live badges.
CURRENT_DECK = (
    "sunspot", "america_chavez", "iceman", "agent_13", "okoye", "scarlet_witch",
    "cable", "ironheart", "shang_chi", "moon_girl", "devil_dinosaur", "spider_woman",
)

CARDS = {
    "america_chavez": Subject("America Chavez", Effect("on_reveal", "buff_deck_top", "Give the next card in your deck +3 Power.", 3)),
    "uatu": Subject("Uatu the Watcher", Effect("game_start", "preview_locations", "See unrevealed locations from game start.")),
    "agent_13": Subject("Agent 13", Effect("on_reveal", "generate_hand", "Add a random card to your hand.", limit=1)),
    "okoye": Subject("Okoye", Effect("on_reveal", "buff_deck", "Give the cards in your deck +1 Power.", 1)),
    "scarlet_witch": Subject("Scarlet Witch", Effect("on_reveal", "replace_location", "Change this location into another location.")),
    "cable": Subject("Cable", Effect("on_reveal", "draw_from_opponent", "Take a card from the opponent's deck into your hand.", limit=1)),
    "ironheart": Subject("Ironheart", Effect("on_reveal", "buff_revealed_allies", "Give up to two other revealed allies +3 Power.", 3, 2)),
    "morph": Subject("Morph", Effect("on_reveal", "copy_opponent_hand", "Transform into a copy of a card in the opponent's hand.", limit=1)),
    "shang_chi": Subject("Shang-Chi", Effect("on_reveal", "destroy_high_power_enemy", "Destroy an enemy with at least 10 Power at this location.", limit=10)),
    "moon_girl": Subject("Moon Girl", Effect("on_reveal", "copy_own_hand", "Copy the cards left in your hand.")),
    "devil_dinosaur": Subject("Devil Dinosaur", Effect("ongoing", "power_per_hand_card", "Gain +2 Power per card in your hand.", 2)),
    "spider_woman": Subject("Spider-Woman", Effect("on_reveal", "afflict_enemy_lane", "Give all enemies at this location -1 Power.", -1)),
    "sunspot": Subject("Sunspot", Effect("end_turn", "power_per_unused_energy", "Gain Power equal to unspent Energy at the end of each turn.", 1)),
    "iceman": Subject("Iceman", Effect("on_reveal", "tax_opponent_hand", "Raise the Cost of one opposing hand card by 1, up to 6.", 1, 6)),
    "armor": Subject("Armor", Effect("ongoing", "prevent_destruction", "Protect all cards at this location from destruction.")),
    "colossus": Subject("Colossus", Effect("ongoing", "protect_self", "Resist destruction, movement and Power reduction.")),
    "cosmo": Subject("Cosmo", Effect("ongoing", "suppress_on_reveal", "Stop On Reveal abilities at this location.")),
}

CARD_NAMES = {
    **{card_id: card.name for card_id, card in CARDS.items()},
    "angela": "Angela",
    "ant_man": "Ant-Man",
    "blade": "Blade",
    "blue_marvel": "Blue Marvel",
    "brood": "Brood",
    "broodling": "Broodling",
    "captain_america": "Captain America",
    "cloak": "Cloak",
    "dazzler": "Dazzler",
    "doctor_doom": "Doctor Doom",
    "doctor_strange": "Doctor Strange",
    "domino": "Domino",
    "ebony_maw": "Ebony Maw",
    "forge": "Forge",
    "gamora": "Gamora",
    "groot": "Groot",
    "hawkeye": "Hawkeye",
    "jessica_jones": "Jessica Jones",
    "klaw": "Klaw",
    "loki": "Loki",
    "mantis": "Mantis",
    "medusa": "Medusa",
    "mister_fantastic": "Mister Fantastic",
    "mister_fantastic_first_steps": "Mister Fantastic First Steps",
    "morbius": "Morbius",
    "nakia": "Nakia",
    "namor": "Namor",
    "nightcrawler": "Nightcrawler",
    "onslaught": "Onslaught",
    "punisher": "The Punisher",
    "quicksilver": "Quicksilver",
    "raptor": "Raptor",
    "rocket_raccoon": "Rocket Raccoon",
    "sauron": "Sauron",
    "scorpion": "Scorpion",
    "sentinel": "Sentinel",
    "shocker": "Shocker",
    "silver_surfer": "Silver Surfer",
    "spider_man": "Spider-Man",
    "squirrel": "Squirrel",
    "star_lord": "Star-Lord",
    "thing": "The Thing",
    "vulture": "Vulture",
    "white_tiger": "White Tiger",
    "wong": "Wong",
    "zombie_horde": "Zombie Horde",
    "zombie_scarlet_witch": "Zombie Scarlet Witch",
}

LOCATIONS = {
    "washington_dc": Subject("Washington D.C.", Effect("continuous", "buff_no_ability", "Cards here without abilities gain +3 Power.", 3)),
    "tinkerers_workshop": Subject("Tinkerer's Workshop", Effect("on_flip", "grant_energy", "Gain 1 extra Energy this turn.", 1)),
    "the_big_house": Subject("The Big House", Effect("continuous", "deny_expensive", "Cards costing 4 or more cannot be played here.", limit=4)),
    "crimson_cosmos": Subject("Crimson Cosmos", Effect("continuous", "deny_cheap", "Cards costing 3 or less cannot be played here.", limit=3)),
    "hellfire_club": Subject("Hellfire Club", Effect("continuous", "deny_exact_cost", "Cards costing 1 cannot be played here.", limit=1)),
    "pit_of_exile": Subject("Pit of Exile", Effect("continuous", "deny_high_power", "Cards with 10 or more Power cannot be played here.", limit=10)),
    "klyntar": Subject("Klyntar", Effect("end_turn", "merge_allies", "Your cards here merge after turn 4.", limit=4)),
    "kyln": Subject("Kyln", Effect("continuous", "lock_after_turn", "Placements end after turn 4.", limit=4)),
    "the_vault": Subject("The Vault", Effect("continuous", "lock_on_turn", "No placements on turn 6.", limit=6)),
    "flooded": Subject("Flooded", Effect("continuous", "deny_placement", "No placements here.")),
    "sanctum_sanctorum": Subject("Sanctum Sanctorum", Effect("continuous", "deny_placement", "No placements here.")),
    "the_space_throne": Subject("The Space Throne", Effect("continuous", "limit_board_slots", "Only one card fits on each side.", limit=1)),
    "kamar_taj": Subject("Kamar-Taj", Effect("continuous", "repeat_on_reveal", "On Reveal abilities here fire twice.", 2)),
    "knowhere": Subject("Knowhere", Effect("continuous", "suppress_on_reveal", "On Reveal abilities here do not trigger.")),
    "wakanda": Subject("Wakanda", Effect("continuous", "prevent_destruction", "Protect all cards here from destruction.")),
    "deep_space": Subject("Deep Space", Effect("continuous", "disable_card_text", "Cards here have their text disabled.")),
    "isle_of_silence": Subject("Isle of Silence", Effect("continuous", "suppress_ongoing", "Disable Ongoing effects here.")),
    "panoptichron": Subject("Panoptichron", Effect("continuous", "buff_created_cards", "Created cards here gain +2 Power.", 2)),
    "sinister_london": Subject("Sinister London", Effect("after_play", "copy_to_other_lane", "Copy a card played here to another location.")),
    "wakandan_embassy": Subject("Wakandan Embassy", Effect("on_flip", "buff_hands", "Add +2 Power to cards in both players' hands.", 2)),
    "stark_tower": Subject("Stark Tower", Effect("end_turn", "buff_location_cards", "All cards here gain +2 Power after turn 5.", 2, 5)),
    "central_park": Subject("Central Park", Effect("on_flip", "add_tokens", "Add a Squirrel to each location.", 1),
                            token_id="squirrel", tokens_each_lane=True),
    "savage_land": Subject("Savage Land", Effect("on_flip", "add_tokens", "Add two Raptors to each side here.", 2),
                           token_id="raptor"),
    "baxter_building": Subject("Baxter Building", Effect(
        "continuous", "buff_other_lanes_if_winning", "The leader here gets +4 Power at each other location.", 4,
    )),
    "hotel_inferno": Subject("Hotel Inferno", Effect("after_play", "banish_enemy_deck_top", "Cards played here this turn banish the top card from the opponent's deck.")),
    "muir_island": Subject("Muir Island", Effect("end_turn", "buff_location_cards", "Cards here gain +1 Power each turn.", 1)),
    "time_theater": Subject("Time Theater", Effect("on_flip", "copy_last_draw", "Your next draw becomes a copy of the card you drew last.")),
    "monster_metropolis": Subject("Monster Metropolis", Effect("continuous", "buff_highest_power", "The strongest cards here gain +3 Power.", 3)),
    "mosh_pit": Subject("Mosh Pit", Effect("end_turn", "buff_front_row", "Front-row cards here gain +1 Power each turn.", 1)),
    "stark_island": Subject("Stark Island", Effect("end_turn", "discount_hand_cards", "Reduce the Cost of a card in each hand by 1 each turn.", -1)),
    "cloning_vats": Subject("Cloning Vats", Effect("after_play", "copy_play_to_hand", "After you play a card here, add a copy to your hand.", limit=1)),
    "elysium": Subject("Elysium", Effect("continuous", "discount_hand_cards", "All cards cost 1 less for both players.", -1)),
    "necrosha": Subject("Necrosha", Effect("continuous", "drain_location_power", "Cards here have -2 Power.", -2)),
    "sewer_system": Subject("Sewer System", Effect("continuous", "drain_location_power", "Cards here have -1 Power.", -1)),
    "the_triskelion": Subject("The Triskelion", Effect("on_flip", "fill_hands", "Fill each player's hand with random cards.")),
    "jotunheim": Subject("Jotunheim", Effect("end_turn", "drain_location_power", "Cards here lose 1 Power at the end of each turn.", -1)),
    "genosha": Subject("Genosha", Effect("end_turn", "destroy_lower_cost_allies", "After turn 5, destroy your cards here except the highest-Cost.", limit=5)),
}

RESTRICTED_EFFECTS = {
    "deny_expensive": ("cost", "at_least"),
    "deny_cheap": ("cost", "at_most"),
    "deny_exact_cost": ("cost", "equal"),
    "deny_high_power": ("power", "at_least"),
}
LOCATION_CARD_RESTRICTIONS = {
    location_id: CardPlayRestriction(*RESTRICTED_EFFECTS[location.effect.kind], location.effect.limit)
    for location_id, location in LOCATIONS.items()
    if location.effect.kind in RESTRICTED_EFFECTS
}


@dataclass(frozen=True)
class LocationBonus:
    location_id: str
    source_lane: int
    target_lanes: tuple[int, ...]
    leader: Literal["mine", "enemy", "tie"] | None
    power_per_lane: int | None


def location_bonuses(
    locations: tuple[str | None, ...], scores: tuple[tuple[int | None, int | None], ...],
) -> tuple[LocationBonus, ...]:
    """Describe bonuses already included in displayed scores, using only numeric leads."""
    bonuses = []
    for source, location_id in enumerate(locations):
        location = LOCATIONS.get(location_id)
        if location is None or location.effect.kind != "buff_other_lanes_if_winning":
            continue
        targets = tuple(i for i in range(len(locations)) if i != source)
        mine, enemy = scores[source] if source < len(scores) else (None, None)
        if mine is None or enemy is None:
            leader, power = None, None
        elif mine == enemy:
            leader, power = "tie", 0
        else:
            leader = "mine" if mine > enemy else "enemy"
            power = location.effect.amount
        bonuses.append(LocationBonus(location_id, source, targets, leader, power))
    return tuple(bonuses)


def name_key(name: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", name.upper())
