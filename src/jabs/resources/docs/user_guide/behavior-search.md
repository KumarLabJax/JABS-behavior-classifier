# Behavior Search

JABS includes a Behavior Search tool designed to help users locate and inspect labeled bouts, predicted bouts, and timeline annotations across a project.

<img src="imgs/search-dialog.png" alt="Behavior Search Dialog" style="max-width: 600px;">

## What is Behavior Search?

Behavior Search allows you to find and review labeled bouts of a specified behavior, classifier predictions (including probability and duration ranges), or timeline annotations and `#hashtags` across your JABS project. When searching predicted bouts, you can filter by confidence threshold to focus on low-confidence predictions that may need review or correction.

## When to Use Behavior Search

- **Reviewing Labeled Data:** Quickly find all labeled bouts of a behavior to ensure consistency and accuracy in your annotations.
- **Refinement:** After training a classifier, search for low confidence predictions to correct errors or add more labeled data.

## How to Use Behavior Search

1. **Open the Behavior Search Dialog:**
    - Use the Ctrl+F (Cmd+F on Mac) shortcut or select Search Behaviors in the Tools menu.
2. **Select Search Mode:**
    - Label Search: find user-labeled bouts
    - Prediction Search: find classifier predictions
    - Timeline Annotation Search: find timeline annotations by primary tag or `#hashtags` in description text
3. **Select a Behavior or Annotation Tag Filter:**
    - For Label or Prediction Search, choose a behavior (or **All Behaviors**) from the dropdown menu.
    - For Timeline Annotation Search, leave **Annotation Tags** blank to match all timeline annotations, or enter one or more tags separated by commas, semicolons, or spaces (for example `#shake, #sick`). You can also pick discovered project tags and `#hashtags` from **Add Tag...**. Tag matching ignores letter case, and you can choose whether results must match **any** listed tag or **all** listed tags. Inline `#hashtags` in description text use 1 to 32 letters, numbers, hyphens, or underscores and include at least one letter so plain numbers such as `Mouse #2` are ignored.
4. **Configure Search Options:**
    - Set filters such as minimum confidence, minimum/maximum duration, etc.
    - Search options may vary based on the selected search mode.
5. **Run the Search:**
    - Click "OK" to scan all project videos for candidate bouts.
6. **Review Results:**
    - The video list will be updated to display the number of search hits next to each video name. 
    - A search toolbar will appear at the top of the main window, showing the total number of results found, as well as navigation buttons to move between results.
    - Search hits will also be highlighted in the timeline view.
7. **Label or Edit Bouts:**
    - Use the standard controls to add or update labels as needed.

## Multi-Class Projects

In a [multi-class project](multi-class.md), every frame belongs to one class, so searches work a little differently:

- **Label Search:** Negative labels are the **None** labels, whichever behavior you search for. "Not behavior" labels left over from binary mode are ignored, as they are in training.
- **Prediction Search:** A positive prediction is a frame assigned to the behavior, and a negative prediction is a frame assigned to any other class, including **None**. The probability range applies to the probability of the behavior you search for, whichever class the frame was assigned to. After you add or remove a behavior, a video's predictions aren't searched until you train and classify again, just as they aren't shown in the timeline.
