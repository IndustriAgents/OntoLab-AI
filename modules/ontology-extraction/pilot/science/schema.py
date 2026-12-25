"""Domain lexicons, defined independently of facts in any individual document."""
from pathlib import Path
import json

# Schema properties read as directed subject, predicate, object.
TOPICS = {
    'reservoirs': [
        'Reservoir or geological formation|is explicitly located in|Named place or basin',
        'Fluid or treatment|increases|Recovery or flow metric',
        'Reservoir or formation|contains|Material or fluid',
        'Model or method|predicts or estimates|Reservoir quantity'],
    'air_quality': [
        'Air pollutant|is measured or reported in|Named place',
        'Named source or activity|emits|Air pollutant',
        'Method or instrument|measures or estimates|Air quality variable',
        'Factor|decreases|Pollutant level'],
    'land_cover': [
        'Original land cover|is converted to|New land cover',
        'Satellite or sensor|supplies|Image or data product',
        'Model or algorithm|maps or forecasts|Land cover or land use variable',
        'Place or landscape|is located within|Larger place',
        'Data product|covers|Geographic area'],
    'irrigation': [
        'Irrigation treatment|is applied to|Crop',
        'Irrigation treatment|increases|Measured outcome',
        'Irrigation treatment|reduces|Measured outcome',
        'Device|contains as component|Part',
        'Experiment site|is located in|Named place'],
    'maize_agronomy': [
        'Crop or variety|is grown in|Named region or site',
        'Treatment or practice|raises|Agronomic outcome',
        'Treatment or practice|lowers|Agronomic outcome',
        'Cultivar|outperforms|Other cultivar',
        'Method or model|estimates or monitors|Crop trait or outcome'],
    'tillage': [
        'Management practice|is applied to|Crop or field type',
        'Management practice|increases|Outcome',
        'Management practice|decreases|Outcome',
        'Crop|is grown after|Preceding crop'],
    'forest_carbon': [
        'Forest or stand|is located in|Named place',
        'Method or model|estimates|Carbon or biomass variable',
        'Sensor or platform|provides|Data product',
        'Model|uses as input|Measured variable or dataset',
        'Factor|increases|Carbon or biomass variable'],
    'wetlands': [
        'Wetland or water body|is located in|Named region',
        'Species or vegetation type|occurs in|Wetland or habitat',
        'Factor|decreases|Ecosystem variable',
        'Factor|increases|Ecosystem variable',
        'Method or data source|maps or monitors|Wetland feature'],
    'coastal_change': [
        'Coastal feature|lies within|Named region',
        'Process or driver|causes or accelerates|Coastal change',
        'Sensor or model|measures or forecasts|Coastal variable'],
    'extreme_rain': [
        'Weather phenomenon|is observed in|Named place',
        'Method or model|forecasts or estimates|Hydrometeorological variable',
        'Model or method|uses|Dataset or input variable',
        'Station or basin|lies within|Named place',
        'Climatic driver|increases|Precipitation variable',
        'Climatic driver|decreases|Precipitation variable'],
    'flood_mapping': [
        'Flood event or risk|is reported for|Named area',
        'Method or model|maps or predicts|Hazard or hydrological variable',
        'Model|uses as input|Factor or dataset',
        'Factor or event|causes or aggravates|Flooding or inundation',
        'Intervention|reduces|Flood impact or risk'],
    'urban_expansion': [
        'Urban region|lies within|Named larger region',
        'Factor|positively affects|Urban or environmental outcome',
        'Factor|negatively affects|Urban or environmental outcome',
        'Model or index|measures or forecasts|Urban variable'],
    'plant_diversity': [
        'Taxon or plant community|occurs in|Habitat or named place',
        'Ecological driver|increases|Diversity or vegetation outcome',
        'Ecological driver|decreases|Diversity or vegetation outcome',
        'Site|is located in|Named place'],
    'mammal_surveys': [
        'Animal taxon|is observed or occurs in|Habitat or named place',
        'Survey method or device|detects or monitors|Taxon',
        'Animal taxon|preys on|Prey taxon',
        'Site or protected area|is located within|Named region',
        'Threat or driver|reduces|Population or occupancy variable'],
    'sediment_pollution': [
        'Metal or contaminant|is detected in|Environmental medium',
        'Sampling site|is located in|Named place',
        'Index or method|assesses|Pollution or risk variable'],
    'mine_engineering': [
        'Mine or mining zone|is located in|Named region',
        'Equipment or support system|contains|Component',
        'Method or model|estimates or monitors|Physical quantity',
        'Control measure|reduces|Engineering problem or quantity'],
    'tunnelling': [
        'Tunnel or excavation|is located within|Named place',
        'Construction activity|causes|Deformation or disturbance',
        'Method or model|predicts or measures|Engineering variable',
        'Support system|includes|Component',
        'Intervention|reduces|Deformation or damage'],
    'slope_mechanics': [
        'Test or simulation|is performed on|Material or specimen type',
        'Model|predicts|Mechanical property or quantity',
        'Factor|increases|Mechanical outcome',
        'Factor|decreases|Mechanical outcome'],
    'machinery_diagnostics': [
        'Diagnostic model or method|detects or classifies|Fault or condition',
        'Model or pipeline|uses as input|Signal or feature',
        'Composite method|incorporates|Component method',
        'Model|is evaluated on|Dataset or test rig',
        'Fault|affects as its host|Machine component',
        'Method|outperforms|Comparison method'],
    'image_segmentation': [
        'Algorithm or model|segments or detects|Visual target',
        'Composite algorithm or network|includes|Named technique or module',
        'Method|is evaluated on|Dataset',
        'Method|outperforms|Comparison method',
        'Method|improves|Metric or quality attribute',
        'Method|takes as input|Image type or modality'],
    'manufacturing_schedule': [
        'Algorithm|solves or targets|Scheduling problem',
        'Model or algorithm|aims to minimize|Objective',
        'Hybrid method|incorporates|Technique or operator',
        'Algorithm|outperforms|Baseline algorithm',
        'Scheduling model|accounts for|Constraint'],
    'freight_logistics': [
        'Optimization method|solves|Logistics problem',
        'Model or strategy|aims to minimize|Objective',
        'Distribution system or network|includes|Facility or transport mode',
        'Logistics measure|reduces|Cost or environmental impact'],
    'building_energy': [
        'Building or area|is located in|Named region',
        'Intervention or factor|reduces|Energy use or emissions',
        'Intervention or factor|increases|Energy use or emissions',
        'Model|predicts or estimates|Energy quantity'],
    'waste_management': [
        'Process or technology|treats or recycles|Waste type',
        'Recovered product|is derived from|Waste material',
        'Strategy|reduces|Environmental or economic cost',
        'Study site or facility|lies within|Named place'],
    'fishery_management': [
        'Fish or aquatic taxon|occurs in|Named place or habitat',
        'Fishing gear or fishery|catches or targets|Aquatic taxon',
        'Assessment method|estimates|Stock or catch variable',
        'Management measure|reduces|Fishing pressure or bycatch'],
    'habitat_connectivity': [
        'Ecological corridor|connects to|Habitat patch or source',
        'Method|identifies or maps|Landscape feature',
        'Site|is located within|Named place']
}


def schema(name):
    parts = (s.split('|') for s in TOPICS[name])
    return {f'p{i}':dict(domain=d,definition=v,range=o)
            for i,(d,v,o) in enumerate(parts,1)}


if __name__=='__main__':
    print(json.dumps({name:schema(name) for name in TOPICS},indent=2))
