"""
Comportement des ouvriers de la scene pelleteuse.usd (Isaac Sim 4.5).

Base sur le comportement officiel d'omni.anim.people (CharacterBehavior), avec
trois differences pour que la scene marche toute seule en appuyant sur Play,
sans rien regler dans le panneau "People Simulation" :

  1. Le trajet de chaque ouvrier est lu dans l'attribut USD `worker:route`
     de son prim racine (/World/Characters/<Nom>), et non dans un fichier
     de commandes global a renseigner dans les reglages.
  2. Le trajet tourne en boucle infinie.
  3. Si le navmesh n'est pas encore cuit (baked), il est lance automatiquement
     et les ouvriers attendent qu'il soit pret avant de partir.

Format d'une ligne de `worker:route` (meme syntaxe qu'omni.anim.people,
sans le nom de l'ouvrier devant) :
    GoTo x y z angle      (angle en degres, ou _ pour "peu importe")
    Idle secondes
    LookAround secondes
"""

import math

import carb
import omni.kit.app

# omni.anim.people (et donc omni.anim.graph) doit etre actif AVANT l'ouverture de la
# scene : sinon le schema AnimationGraphAPI n'est pas connu quand la scene est
# chargee, et les ouvriers ne peuvent pas etre animes ("does not apply AnimationGraphAPI").
_ext_mgr = omni.kit.app.get_app().get_extension_manager()
_stage_loaded_too_early = None   # scene ouverte avant l'activation d'omni.anim.people
if not _ext_mgr.is_extension_enabled("omni.anim.people"):
    import omni.usd as _usd
    _stage_loaded_too_early = _usd.get_context().get_stage()
    _ext_mgr.set_extension_enabled_immediate("omni.anim.people", True)
    carb.log_error(
        "[ouvriers] omni.anim.people n'etait pas actif a l'ouverture de la scene : les ouvriers "
        "ne peuvent pas etre animes. Faites File > Reopen (l'extension est maintenant active). "
        "Pour ne plus avoir le probleme : Window > Extensions > 'omni.anim.people' > AUTOLOAD."
    )

import omni.anim.navigation.core as nav  # noqa: E402
import omni.usd  # noqa: E402

# On importe le MODULE (et pas la classe) : omni.kit.scripting instancie toutes
# les sous-classes de BehaviorScript presentes dans ce fichier.
import omni.anim.people.scripts.character_behavior as _people  # noqa: E402

ROUTE_ATTR = "worker:route"
_navmesh_bake_requested = False


class WorkerBehavior(_people.CharacterBehavior):
    """Ouvrier qui parcourt en boucle le trajet stocke dans `worker:route`."""

    def _route_prim(self):
        stage = omni.usd.get_context().get_stage()
        prim = stage.GetPrimAtPath(str(self.prim_path)) if stage else None
        while prim and prim.IsValid() and not prim.IsPseudoRoot():
            if prim.HasAttribute(ROUTE_ATTR):
                return prim
            prim = prim.GetParent()
        return None

    # --- nom de l'agent = nom du prim qui porte le trajet (ex. "Ouvrier_01")
    def get_agent_name(self):
        prim = self._route_prim()
        if prim is not None:
            return prim.GetName()
        return super().get_agent_name()

    # --- reglages forces : navmesh + evitement + boucle infinie
    def renew_character_state(self):
        super().renew_character_state()
        self.number_of_loop = math.inf
        self.navmeshEnabled = True
        self.avoidanceOn = True

    # --- trajet lu dans l'USD au lieu du fichier de commandes global
    def read_commands_from_file(self):
        prim = self._route_prim()
        if prim is None:
            carb.log_warn(f"[ouvriers] {self.prim_path} : pas d'attribut '{ROUTE_ATTR}', l'ouvrier reste immobile.")
            return []
        lines = prim.GetAttribute(ROUTE_ATTR).Get() or []
        return [f"{self.character_name} {line.strip()}" for line in lines if line.strip()]

    # --- attendre le navmesh (et le cuire s'il n'existe pas encore)
    def init_character(self):
        global _navmesh_bake_requested
        if _stage_loaded_too_early is not None and \
                omni.usd.get_context().get_stage() == _stage_loaded_too_early:
            return False   # scene a rouvrir, voir le message d'erreur ci-dessus
        inav = nav.acquire_interface()
        if inav.get_navmesh() is None:
            if not _navmesh_bake_requested:
                carb.log_info("[ouvriers] navmesh absent : cuisson lancee, les ouvriers attendent.")
                inav.start_navmesh_baking()
                _navmesh_bake_requested = True
            return False
        _navmesh_bake_requested = False
        return super().init_character()
