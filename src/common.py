"""Utilidades compartilhadas (sem TensorFlow): dataset, split sem vazamento e labels."""
import json
import os
import random
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

IMG_SIZE = 160
IMG_EXTS = {".png", ".jpg", ".jpeg", ".jfif", ".webp", ".avif", ".bmp", ".gif"}
ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
MODEL_DIR = ROOT / "models"
GRAY = 128  # cor de fundo usada em treino (val) e inferência -> tem que ser a mesma

RENDER_PREFIX = "3d_"  # imagens feitas pelo gerador3d (3d_0001.png)
REAL_PREFIX = "real_"  # fotos de verdade, confirmadas no app (fotos_reais/)

# Nomes do pacote datasettemp que não são os da PokeAPI. Sem isso, cada um viraria duas classes.
ALIASES = {"nidoran♀": "nidoran-f", "nidoran♂": "nidoran-m", "farfetch-d": "farfetchd", "mr.-mime": "mr-mime",
           "mime-jr.": "mime-jr", "frillish": "frillish-male", "jellicent": "jellicent-male",
           "pyroar": "pyroar-male", "flabébé": "flabebe", "mimikyu": "mimikyu-disguised", "type:-null": "type-null",
           "sirfetch'd": "sirfetchd", "sirfetch-d": "sirfetchd", "mr.-rime": "mr-rime"}

# Pokémon que o datasettemp separa por forma ("Deoxys (Attack Forme)"): todas viram um só, com o nome da PokeAPI.
FORMS = {"deoxys": "deoxys-normal", "burmy": "burmy", "wormadam": "wormadam-plant", "giratina": "giratina-altered",
         "shaymin": "shaymin-land", "basculin": "basculin-red-striped", "darmanitan": "darmanitan-standard",
         "tornadus": "tornadus-incarnate", "thundurus": "thundurus-incarnate", "landorus": "landorus-incarnate",
         "keldeo": "keldeo-ordinary", "meloetta": "meloetta-aria",
         "meowstic": "meowstic-male", "aegislash": "aegislash-shield", "pumpkaboo": "pumpkaboo-average",
         "gourgeist": "gourgeist-average", "zygarde": "zygarde-50", "hoopa": "hoopa", "oricorio": "oricorio-baile",
         "lycanroc": "lycanroc-midday", "wishiwashi": "wishiwashi-solo", "minior": "minior-red-meteor",
         "toxtricity": "toxtricity-amped", "eiscue": "eiscue-ice", "indeedee": "indeedee-male",
         "morpeko": "morpeko-full-belly", "zacian": "zacian", "zamazenta": "zamazenta",
         "urshifu": "urshifu-single-strike", "basculegion": "basculegion-male", "enamorus": "enamorus-incarnate",
         "oinkologne": "oinkologne-male", "maushold": "maushold-family-of-four", "palafin": "palafin-zero",
         "squawkabilly": "squawkabilly-green-plumage", "tatsugiri": "tatsugiri-curly", "gimmighoul": "gimmighoul",
         "dudunsparce": "dudunsparce-two-segment", "ogerpon": "ogerpon", "terapagos": "terapagos"}

# Modelos 3D que vêm esticados, sem cor ou em pedaços: as imagens 3d_... deles ficam fora do treino.
BAD_RENDERS = set("""
ekans dratini dragonair chikorita suicune seviper milotic rayquaza burmy lopunny magmortar snivy servine serperior
darmanitan-standard cofagrigus ferrothorn eelektrik lampent chandelure flabebe floette florges honedge zygarde-50
comfey pyukumuku drampa dhelmise marshadow meltan silicobra falinks spectrier basculegion-male quaquaval grafaiai
gholdengo hydrapple pecharunt
""".split())

# Pokémon de cada geração, com o nome da PokeAPI (opção --geracoes).
GEN1 = set("""
bulbasaur ivysaur venusaur charmander charmeleon charizard squirtle wartortle blastoise caterpie metapod butterfree
weedle kakuna beedrill pidgey pidgeotto pidgeot rattata raticate spearow fearow ekans arbok pikachu raichu sandshrew
sandslash nidoran-f nidorina nidoqueen nidoran-m nidorino nidoking clefairy clefable vulpix ninetales jigglypuff
wigglytuff zubat golbat oddish gloom vileplume paras parasect venonat venomoth diglett dugtrio meowth persian psyduck
golduck mankey primeape growlithe arcanine poliwag poliwhirl poliwrath abra kadabra alakazam machop machoke machamp
bellsprout weepinbell victreebel tentacool tentacruel geodude graveler golem ponyta rapidash slowpoke slowbro magnemite
magneton farfetchd doduo dodrio seel dewgong grimer muk shellder cloyster gastly haunter gengar onix drowzee hypno krabby
kingler voltorb electrode exeggcute exeggutor cubone marowak hitmonlee hitmonchan lickitung koffing weezing rhyhorn rhydon
chansey tangela kangaskhan horsea seadra goldeen seaking staryu starmie mr-mime scyther jynx electabuzz magmar pinsir
tauros magikarp gyarados lapras ditto eevee vaporeon jolteon flareon porygon omanyte omastar kabuto kabutops aerodactyl
snorlax articuno zapdos moltres dratini dragonair dragonite mewtwo mew
""".split())
GEN2 = set("""
chikorita bayleef meganium cyndaquil quilava typhlosion totodile croconaw feraligatr sentret furret hoothoot
noctowl ledyba ledian spinarak ariados crobat chinchou lanturn pichu cleffa igglybuff togepi togetic natu xatu
mareep flaaffy ampharos bellossom marill azumarill sudowoodo politoed hoppip skiploom jumpluff aipom sunkern
sunflora yanma wooper quagsire espeon umbreon murkrow slowking misdreavus unown wobbuffet girafarig pineco
forretress dunsparce gligar steelix snubbull granbull qwilfish scizor shuckle heracross sneasel teddiursa ursaring
slugma magcargo swinub piloswine corsola remoraid octillery delibird mantine skarmory houndour houndoom kingdra
phanpy donphan porygon2 stantler smeargle tyrogue hitmontop smoochum elekid magby miltank blissey raikou entei
suicune larvitar pupitar tyranitar lugia ho-oh celebi
""".split())
GEN3 = set("""
treecko grovyle sceptile torchic combusken blaziken mudkip marshtomp swampert poochyena mightyena zigzagoon linoone
wurmple silcoon beautifly cascoon dustox lotad lombre ludicolo seedot nuzleaf shiftry taillow swellow wingull pelipper
ralts kirlia gardevoir surskit masquerain shroomish breloom slakoth vigoroth slaking nincada ninjask shedinja whismur
loudred exploud makuhita hariyama azurill nosepass skitty delcatty sableye mawile aron lairon aggron meditite medicham
electrike manectric plusle minun volbeat illumise roselia gulpin swalot carvanha sharpedo wailmer wailord numel
camerupt torkoal spoink grumpig spinda trapinch vibrava flygon cacnea cacturne swablu altaria zangoose seviper
lunatone solrock barboach whiscash corphish crawdaunt baltoy claydol lileep cradily anorith armaldo feebas milotic
castform kecleon shuppet banette duskull dusclops tropius chimecho absol wynaut snorunt glalie spheal sealeo walrein
clamperl huntail gorebyss relicanth luvdisc bagon shelgon salamence beldum metang metagross regirock regice registeel
latias latios kyogre groudon rayquaza jirachi deoxys-normal
""".split())
GEN4 = set("""
turtwig grotle torterra chimchar monferno infernape piplup prinplup empoleon starly staravia staraptor bidoof bibarel
kricketot kricketune shinx luxio luxray budew roserade cranidos rampardos shieldon bastiodon burmy wormadam-plant
mothim combee vespiquen pachirisu buizel floatzel cherubi cherrim shellos gastrodon ambipom drifloon drifblim buneary
lopunny mismagius honchkrow glameow purugly chingling stunky skuntank bronzor bronzong bonsly mime-jr happiny chatot
spiritomb gible gabite garchomp munchlax riolu lucario hippopotas hippowdon skorupi drapion croagunk toxicroak
carnivine finneon lumineon mantyke snover abomasnow weavile magnezone lickilicky rhyperior tangrowth electivire
magmortar togekiss yanmega leafeon glaceon gliscor mamoswine porygon-z gallade probopass dusknoir froslass rotom uxie
mesprit azelf dialga palkia heatran regigigas giratina-altered cresselia phione manaphy darkrai shaymin-land arceus
""".split())
GEN5 = set("""
victini snivy servine serperior tepig pignite emboar oshawott dewott samurott patrat watchog lillipup herdier
stoutland purrloin liepard pansage simisage pansear simisear panpour simipour munna musharna pidove tranquill unfezant
blitzle zebstrika roggenrola boldore gigalith woobat swoobat drilbur excadrill audino timburr gurdurr conkeldurr
tympole palpitoad seismitoad throh sawk sewaddle swadloon leavanny venipede whirlipede scolipede cottonee whimsicott
petilil lilligant basculin-red-striped sandile krokorok krookodile darumaka darmanitan-standard maractus dwebble
crustle scraggy scrafty sigilyph yamask cofagrigus tirtouga carracosta archen archeops trubbish garbodor zorua zoroark
minccino cinccino gothita gothorita gothitelle solosis duosion reuniclus ducklett swanna vanillite vanillish vanilluxe
deerling sawsbuck emolga karrablast escavalier foongus amoonguss frillish-male jellicent-male alomomola joltik
galvantula ferroseed ferrothorn klink klang klinklang tynamo eelektrik eelektross elgyem beheeyem litwick lampent
chandelure axew fraxure haxorus cubchoo beartic cryogonal shelmet accelgor stunfisk mienfoo mienshao druddigon golett
golurk pawniard bisharp bouffalant rufflet braviary vullaby mandibuzz heatmor durant deino zweilous hydreigon larvesta
volcarona cobalion terrakion virizion tornadus-incarnate thundurus-incarnate reshiram zekrom landorus-incarnate kyurem
keldeo-ordinary meloetta-aria genesect
""".split())
GEN6 = set("""
chespin quilladin chesnaught fennekin braixen delphox froakie frogadier greninja bunnelby diggersby fletchling
fletchinder talonflame scatterbug spewpa vivillon litleo pyroar-male flabebe floette florges skiddo gogoat pancham
pangoro furfrou espurr meowstic-male honedge doublade aegislash-shield spritzee aromatisse swirlix slurpuff inkay
malamar binacle barbaracle skrelp dragalge clauncher clawitzer helioptile heliolisk tyrunt tyrantrum amaura aurorus
sylveon hawlucha dedenne carbink goomy sliggoo goodra klefki phantump trevenant pumpkaboo-average gourgeist-average
bergmite avalugg noibat noivern xerneas yveltal zygarde-50 diancie hoopa volcanion
""".split())
GEN7 = set("""
rowlet dartrix decidueye litten torracat incineroar popplio brionne primarina pikipek trumbeak toucannon yungoos
gumshoos grubbin charjabug vikavolt crabrawler crabominable oricorio-baile cutiefly ribombee rockruff lycanroc-midday
wishiwashi-solo mareanie toxapex mudbray mudsdale dewpider araquanid fomantis lurantis morelull shiinotic salandit
salazzle stufful bewear bounsweet steenee tsareena comfey oranguru passimian wimpod golisopod sandygast palossand
pyukumuku type-null silvally minior-red-meteor komala turtonator togedemaru mimikyu-disguised bruxish drampa dhelmise
jangmo-o hakamo-o kommo-o tapu-koko tapu-lele tapu-bulu tapu-fini cosmog cosmoem solgaleo lunala nihilego buzzwole
pheromosa xurkitree celesteela kartana guzzlord necrozma magearna marshadow poipole naganadel stakataka blacephalon
zeraora meltan melmetal
""".split())
GEN8 = set("""
grookey thwackey rillaboom scorbunny raboot cinderace sobble drizzile inteleon skwovet greedent rookidee corvisquire
corviknight blipbug dottler orbeetle nickit thievul gossifleur eldegoss wooloo dubwool chewtle drednaw yamper boltund
rolycoly carkol coalossal applin flapple appletun silicobra sandaconda cramorant arrokuda barraskewda toxel
toxtricity-amped sizzlipede centiskorch clobbopus grapploct sinistea polteageist hatenna hattrem hatterene impidimp
morgrem grimmsnarl obstagoon perrserker cursola sirfetchd mr-rime runerigus milcery alcremie falinks pincurchin snom
frosmoth stonjourner eiscue-ice indeedee-male morpeko-full-belly cufant copperajah dracozolt arctozolt dracovish
arctovish duraludon dreepy drakloak dragapult zacian zamazenta eternatus kubfu urshifu-single-strike zarude regieleki
regidrago glastrier spectrier calyrex wyrdeer kleavor ursaluna basculegion-male sneasler overqwil enamorus-incarnate
""".split())
GEN9 = set("""
sprigatito floragato meowscarada fuecoco crocalor skeledirge quaxly quaxwell quaquaval lechonk oinkologne-male
tarountula spidops nymble lokix pawmi pawmo pawmot tandemaus maushold-family-of-four fidough dachsbun smoliv dolliv
arboliva squawkabilly-green-plumage nacli naclstack garganacl charcadet armarouge ceruledge tadbulb bellibolt wattrel
kilowattrel maschiff mabosstiff shroodle grafaiai bramblin brambleghast toedscool toedscruel klawf capsakid scovillain
rellor rabsca flittle espathra tinkatink tinkatuff tinkaton wiglett wugtrio bombirdier finizen palafin-zero varoom
revavroom cyclizar orthworm glimmet glimmora greavard houndstone flamigo cetoddle cetitan veluza dondozo
tatsugiri-curly annihilape clodsire farigiraf dudunsparce-two-segment kingambit great-tusk scream-tail brute-bonnet
flutter-mane slither-wing sandy-shocks iron-treads iron-bundle iron-hands iron-jugulis iron-moth iron-thorns frigibax
arctibax baxcalibur gimmighoul gholdengo wo-chien chien-pao ting-lu chi-yu roaring-moon iron-valiant koraidon miraidon
walking-wake iron-leaves dipplin poltchageist sinistcha okidogi munkidori fezandipiti ogerpon archaludon hydrapple
gouging-fire raging-bolt iron-boulder iron-crown terapagos pecharunt
""".split())
GENERATIONS = {1: GEN1, 2: GEN2, 3: GEN3, 4: GEN4, 5: GEN5, 6: GEN6, 7: GEN7, 8: GEN8, 9: GEN9}

_AUG = re.compile(r"_aug\d+", re.I)


def source_id(path):
    """Desenho de origem: tudo que é o mesmo desenho (ou quase) fica do mesmo lado da divisão treino/validação.
    '012_aug3.png' -> '012' | 'api_gen4_platinum-back.png' -> 'api_gen4'
    'real_20261225-101500_ab12.jpg' -> 'real_20261225'
    'Pikachu.png' e 'Pikachu_new.png' (datasettemp) são a arte oficial, a mesma de 'api_artwork_front.png'."""
    path = Path(path)
    stem = _AUG.sub("", path.stem)
    if stem.startswith("api_"):
        return "_".join(stem.split("_")[:2])
    if stem.startswith(REAL_PREFIX):  # fotos do mesmo dia costumam ser quase iguais
        return stem.split("-")[0]
    if class_name(re.sub(r"_new$", "", stem)) == class_name(path.parent.name):
        return "api_artwork"
    return stem


def resolve_dataset_dir(dataset_dir=DATASET_DIR):
    """Aceita dataset/<classe>/ e também dataset/pokemon/<classe>/ (como no README)."""
    d = Path(dataset_dir)
    subs = [p for p in d.iterdir() if p.is_dir()]
    if len(subs) == 1 and subs[0].name == "pokemon":
        return subs[0]
    return d


def names_of(generations):
    """[1, 2] -> nomes dessas gerações; vazio ou None -> None (todas as pastas)."""
    return set().union(*(GENERATIONS[g] for g in generations)) if generations else None


def class_name(folder):
    """'Aipom' e 'aipom' são o mesmo Pokémon -> 'aipom' (minúsculo, hífen no lugar de espaço/_),
    que é o formato da PokeAPI. Sem isso o Linux trata as duas pastas como classes diferentes."""
    name = folder.strip().lower().replace(" ", "-").replace("_", "-")
    base, form, _ = name.partition("-(")
    if form and base in FORMS:
        return FORMS[base]
    return ALIASES.get(name, name)


def list_dataset(dataset_dirs=DATASET_DIR, only=None):
    """Aceita uma pasta ou várias (ex.: dataset + datasettemp).
    Pastas de Pokémon com o mesmo nome nos dois pacotes viram UMA classe só.
    only: se vier, usa só esses Pokémon (ex.: names_of([1, 2])) e ignora as outras pastas.
    -> (classes ordenadas, [(caminho, indice_da_classe), ...])"""
    if isinstance(dataset_dirs, (str, Path)):
        dataset_dirs = [dataset_dirs]
    dirs = [resolve_dataset_dir(d) for d in dataset_dirs]
    classes = sorted({class_name(p.name) for d in dirs for p in d.iterdir() if p.is_dir()
                      and (only is None or class_name(p.name) in only)})
    index = {c: i for i, c in enumerate(classes)}
    items = []
    for d in dirs:
        for cls_dir in sorted(p for p in d.iterdir() if p.is_dir() and class_name(p.name) in index):
            for p in sorted(cls_dir.iterdir()):
                if p.suffix.lower() in IMG_EXTS and not p.name.startswith("."):
                    items.append((str(p), index[class_name(cls_dir.name)]))
    return classes, items


def open_rgba(path, max_side=512):
    """Abre pelo conteúdo, não pela extensão (JPEG com nome .png, webp...), e corrige a rotação da câmera,
    igual à API faz. Foto gigante é diminuída em memória; o arquivo original não muda."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGBA")
    im.thumbnail((max_side, max_side), Image.BILINEAR)
    return im


def drop_unreadable(items):
    """Tira da lista as imagens que não abrem, mostrando quais são (antes elas sumiam do treino sem aviso)."""
    def ok(item):
        try:
            open_rgba(item[0])
            return True
        except Exception:
            return False
    with ThreadPoolExecutor(os.cpu_count() or 4) as pool:
        good = list(pool.map(ok, items))
    bad = [p for (p, _), g in zip(items, good) if not g]
    if bad:
        print(f"{len(bad)} imagens não abrem e ficam fora:")
        for p in bad[:20]:
            print(f"  {p}")
        if len(bad) > 20:
            print(f"  ... e mais {len(bad) - 20}")
    return [it for it, g in zip(items, good) if g]


def cap_per_class(items, max_per_class, seed=42):
    """Limita imagens por classe (sorteio fixo). 0/None = sem limite."""
    if not max_per_class:
        return items
    rng = random.Random(seed)
    by = defaultdict(list)
    for it in items:
        by[it[1]].append(it)
    out = []
    for _, lst in sorted(by.items()):
        lst = sorted(lst)
        rng.shuffle(lst)
        out.extend(lst[:max_per_class])
    return out


def group_split(items, val_frac=0.2, seed=42):
    """Split por sprite de origem e por classe.

    Cópias aumentadas (_augN) ficam do mesmo lado que o original. Sem isso, a
    acurácia de validação fica inflada (a rede "já viu" a imagem no treino).
    Imagens do gerador3d vão todas para o treino: são o mesmo modelo de vários ângulos,
    e a validação só diz algo útil se for feita com imagens de verdade.
    """
    rng = random.Random(seed)
    by_class = defaultdict(lambda: defaultdict(list))
    for path, y in items:
        by_class[y][source_id(path)].append(path)
    train, val = [], []
    for y, groups in sorted(by_class.items()):
        renders = sorted(k for k in groups if k.startswith(RENDER_PREFIX))
        train.extend((p, y) for k in renders for p in groups[k])
        keys = sorted(k for k in groups if not k.startswith(RENDER_PREFIX))
        rng.shuffle(keys)
        n_val = max(1, round(len(keys) * val_frac)) if len(keys) > 1 or (keys and renders) else 0
        val_keys = set(keys[:n_val])
        for k in keys:
            (val if k in val_keys else train).extend((p, y) for p in groups[k])
    return train, val


def save_labels(classes, out_dir=MODEL_DIR):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "class_names.json").write_text(json.dumps(classes, ensure_ascii=False, indent=1), "utf-8")


def load_labels(path=MODEL_DIR / "class_names.json"):
    return json.loads(Path(path).read_text("utf-8"))
