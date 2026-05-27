import os
import pandas as pd

os.makedirs("data/fake_news", exist_ok=True)

rows = [
    ["Government announces new education reform", "The ministry presented a new education reform focused on digital learning and teacher support.", 0],
    ["Scientists publish climate research", "Researchers published a peer reviewed study about climate patterns and environmental changes.", 0],
    ["Local hospital opens new department", "The hospital opened a new cardiology department with modern equipment and trained staff.", 0],
    ["City council approves transport plan", "Officials approved a public transport development plan after several months of discussion.", 0],
    ["University launches scholarship program", "The university announced scholarships for students with strong academic performance.", 0],

    ["Aliens secretly control world banks", "Anonymous sources claim that aliens control global banks using hidden underground computers.", 1],
    ["Miracle pill cures every disease overnight", "A viral post says one pill can cure all diseases without doctors or medical evidence.", 1],
    ["Celebrity found living on the moon", "Internet rumors claim that a famous celebrity secretly moved to the moon last year.", 1],
    ["Secret machine makes people invisible", "A blog post claims scientists built a machine that can make people invisible instantly.", 1],
    ["Government replaces birds with drones", "A conspiracy article claims all city birds are actually surveillance drones.", 1],
]

extra = []
for i in range(10):
    for title, text, label in rows:
        extra.append([title + f" #{i}", text, label])

df = pd.DataFrame(extra, columns=["title", "text", "label"])
df.to_csv("data/fake_news/train.csv", index=False)

print("Fake News demo dataset створено: data/fake_news/train.csv")
