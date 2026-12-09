# Vidmots-forritun-lokaverkefni
Þetta er lokaverkefni fyrir viðmóts forritunar áfangan í Tækniskólanum. 
# verkefna lýsing 
Ég mun gera einfaldan leik í godot sem mun hafa python script til að gera hand gesture frá mediapipe. Python góðin mun svo gefa godot gögn til að vinna með og þau verða notuð til að stjórna leiknum.

# Handstýring
Python-forritið notar `gesture_recognizer.task`-líkanið til að greina handabendingar.
Þegar það greinir `Closed_Fist` heldur það niðri Space, `Pointing_Up` heldur niðri W
og `Open_Palm` heldur niðri S. Lykli er sleppt þegar bendingin hverfur. Bending þarf
að ná að minnsta kosti 0,5 öryggi. Godot-leikurinn þarf að vera með lyklaborðsfókus
svo hann taki við lyklunum.

Settu upp Python-pakkana í virka sýndarumhverfinu með `python -m pip install -r requirements.txt`.
