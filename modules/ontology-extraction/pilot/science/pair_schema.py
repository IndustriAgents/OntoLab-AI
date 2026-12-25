"""Fresh directed scientific schemas in priority order, specified before scoring."""

FRESH = {
    "archaeological_sites": [
        "archaeological site|is located in|geographic region",
        "artifact or remain|was found at|site or deposit",
        "artifact or site|dates to|time period",
        "artifact or tool|is made from|material",
    ],
    "transport_access": [
        "transit system or station|serves|place",
        "transport intervention|reduces|cost, emissions or travel time",
        "transit feature|increases|accessibility or ridership",
        "model or method|estimates or predicts|transport quantity",
    ],
    "geodetic_mapping": [
        "mapping method|uses|sensor or data source",
        "model or algorithm|estimates or detects|spatial feature or quantity",
        "mapping method|reduces|error or computation time",
        "survey site|is located in|region",
    ],
    "industrial_robots": [
        "robot or mechanism|contains|mechanical component",
        "control method|uses|algorithm or sensor",
        "robotic method|reduces|error or resource cost",
        "robot or manipulator|performs|task",
    ],
    "industrial_alloys": [
        "alloy or composite|contains|material or element",
        "treatment or material change|increases|material property",
        "treatment or material change|decreases|material property",
        "analysis technique|measures or characterizes|material feature",
    ],
    "economics_innovation": [
        "economic factor or policy|increases|innovation or business outcome",
        "economic factor or policy|reduces|innovation or business outcome",
        "mechanism|mediates|effect or relationship",
        "model or analysis|uses|dataset or indicator",
    ],
    "optical_imaging": [
        "imaging system|includes|optical component",
        "imaging method|detects or measures|feature or quantity",
        "imaging technique|improves|image quality metric",
        "imaging technique|reduces|noise or artifact",
    ],
    "air_navigation": [
        "airport or route|serves|location",
        "model or technique|predicts|aviation outcome",
        "operational factor|increases|delay or risk",
        "aviation measure|reduces|emissions, delay or cost",
    ],
    "wind_climate": [
        "weather event|affects|place",
        "atmospheric factor|increases|meteorological quantity",
        "forecast method|predicts or estimates|weather variable",
        "model or analysis|uses|climate dataset or observation",
    ],
    "agriculture_markets": [
        "market or country|exports|commodity",
        "economic driver|increases|agricultural price or market outcome",
        "economic driver|decreases|agricultural price or market outcome",
        "model or method|estimates or forecasts|market indicator",
    ],
    "sunlight_power": [
        "model or method|predicts or estimates|solar quantity",
        "forecast model|uses|input or technique",
        "solar system|includes|component",
        "environmental factor|reduces|solar output or radiation",
    ],
    "snowpack": [
        "observation method|measures or estimates|snow or ice property",
        "environmental factor|increases|snow or permafrost variable",
        "environmental factor|decreases|snow or permafrost variable",
        "study site|is located in|region",
    ],
    "adhesive_materials": [
        "composite|contains|material or component",
        "treatment or component|increases|material property",
        "treatment or component|decreases|material property",
        "analysis technique|measures or characterizes|material feature",
    ],
    "music_analysis": [
        "musical work or style|has|musical feature",
        "method or model|identifies or predicts|musical attribute",
        "musical stimulus|elicits|response",
        "model or analysis|uses|audio feature or dataset",
    ],
    "sports_tactics": [
        "sport or team|uses|tactic or formation",
        "factor or tactic|increases|performance outcome",
        "factor or tactic|decreases|performance outcome",
        "model or metric|evaluates or predicts|sporting outcome",
    ],
    "welding": [
        "manufacturing method|uses|material or tool",
        "process parameter|increases|material or surface property",
        "process parameter|decreases|material or surface property",
        "model or method|predicts or estimates|process outcome",
    ],
}
