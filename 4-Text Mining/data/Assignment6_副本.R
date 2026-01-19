---
title: "Assignment6"
output: html_document
date: "2025-12-13"
---

```{r}
wiki_titles <- c(
  # -------------------------------------------------------
  # Group A: Wild Animals (野生动物 - 50个)
  # 涵盖陆地、海洋、天空、爬行等多种类，词汇特征：Hunter, Prey, Habitat, Wild
  # -------------------------------------------------------
  "Lion", "Tiger", "Leopard", "Cheetah", "Jaguar",
  "African elephant", "Asian elephant", "Rhinoceros", "Hippopotamus", "Giraffe",
  "Zebra", "Gorilla", "Chimpanzee", "Orangutan", "Blue whale",
  "Killer whale", "Great white shark", "Hammerhead shark", "Dolphin", "Polar bear",
  "Brown bear", "Grizzly bear", "Panda", "Koala", "Kangaroo",
  "Wolf", "Fox", "Coyote", "Hyena", "Jackal",
  "Eagle", "Hawk", "Falcon", "Owl", "Vulture",
  "Crocodile", "Alligator", "Komodo dragon", "Python", "Cobra",
  "Rattlesnake", "Chameleon", "Iguana", "Lemur", "Meerkat",
  "Warthog", "Bison", "Moose", "Elk", "Gazelle",

  # -------------------------------------------------------
  # Group B: Domesticated / Pets (家养/宠物 - 50个)
  # 涵盖农场动物、常见宠物、具体猫狗品种，词汇特征：Breed, Domestic, Human, Owner
  # -------------------------------------------------------
  # 1. 核心家畜 (Farm/Livestock)
  "Dog", "Cat", "Horse", "Cow", "Pig",
  "Sheep", "Goat", "Chicken", "Duck", "Goose",
  "Turkey", "Donkey", "Mule", "Rabbit", "Camel",
  "Llama", "Alpaca", "Yak", "Water buffalo", "Reindeer",
  "Pigeon", "Guineafowl", "Quail", "Honey bee", "Silkworm",
  
  # 2. 常见小宠 (Small Pets)
  "Guinea pig", "Hamster", "Gerbil", "Ferret", "Chinchilla",
  "Hedgehog", "Goldfish", "Koi", "Guppy", "Betta",
  "Parrot", "Cockatiel", "Budgerigar", "Canary", "Lovebird",
  
  # 3. 著名狗品种 (Dog Breeds - 强化"Pet"特征)
  "Golden Retriever", "German Shepherd", "Labrador Retriever", "Bulldog", "Poodle",
  "Beagle", "Rottweiler", "Boxer", "Dachshund", "Siberian Husky"
)
```

```{r}
library(httr)
library(jsonlite)
library(stringr)

get_wiki_text <- function(title) {
  url <- paste0(
    "https://en.wikipedia.org/w/api.php?",
    "action=query",
    "&prop=extracts",
    "&explaintext=TRUE",
    "&format=json",
    "&titles=", URLencode(title)
  )
  
  response <- GET(url)
  data <- fromJSON(httr::content(response, "text", encoding = "UTF-8"))
  
  pages <- data$query$pages
  text <- pages[[1]]$extract
  
  return(text)
}

```

```{r}
texts <- sapply(wiki_titles, get_wiki_text, USE.NAMES = FALSE)
```

```{r}
length(texts)
nchar(texts[1])
```


```{r}
library(tm)

myCorpus <- Corpus(VectorSource(texts))
```

```{r}
library(tm)
library(SnowballC)
library(wordcloud)
library(syuzhet)

toSpace <- content_transformer(function(x, pattern) gsub(pattern, " ", x))

myCorpus <- tm_map(myCorpus, toSpace, "/")
myCorpus <- tm_map(myCorpus, toSpace, "@")
myCorpus <- tm_map(myCorpus, toSpace, "\\|")

myCorpus <- tm_map(myCorpus, content_transformer(tolower))
myCorpus <- tm_map(myCorpus, removeNumbers)
myCorpus <- tm_map(myCorpus, removeWords, stopwords("english"))
myCorpus <- tm_map(myCorpus, removePunctuation)
myCorpus <- tm_map(myCorpus, stripWhitespace)
myCorpus <- tm_map(myCorpus, toSpace, "-")
myCorpus <- tm_map(myCorpus, toSpace, "–") 
myCorpus <- tm_map(myCorpus, toSpace, "—")

myStopwords <- c("said", "will", "can", "also")
myCorpus <- tm_map(myCorpus, removeWords, myStopwords)

myCorpus <- tm_map(myCorpus, stemDocument)
myCorpus <- tm_map(myCorpus, removePunctuation)

```
```{r}
tdm <- TermDocumentMatrix(myCorpus)
tdm

```
```{r}
dtm <- DocumentTermMatrix(myCorpus)
dtm

```
```{r}
dtm_cleaned <- removeSparseTerms(dtm, sparse = 0.99)
dtm_cleaned

```

```{r}
m <- as.matrix(dtm_cleaned)
dim(m)

```
```{r}
colnames(m) <- dtm_cleaned$dimnames$Terms
rownames(m) <- paste0("Doc_", 1:nrow(m))

```

## Word frequency Analysis

```{r}
term_frequency <- as.matrix(colSums(m))
rownames(term_frequency) <- dtm_cleaned$dimnames$Terms
```

```{r}
hist(term_frequency, 
     breaks = 100,
     main = "Distribution of Term Frequencies",
     xlab = "Term Frequency")
```
```{r}
wordcloud(
  words = rownames(term_frequency),
  freq = term_frequency,
  min.freq = 5,
  max.words = 100,
  random.order = FALSE
)
```

## Sentiment Score Analysis

```{r}
clean_texts <- sapply(myCorpus, as.character)
sentiment_scores <- get_sentiment(clean_texts, method = "bing")
summary(sentiment_scores)

hist(sentiment_scores,
     breaks = 30,
     main = "Sentiment Score Distribution",
     xlab = "Sentiment Score")

mean(sentiment_scores)

```

## Clustering Analysis (因为是同一个类别的50多个词条，所以没有分的很开，聚类结果比较奇怪)

```{r}
m_scale <- scale(m)
```

```{r}
# Scree Plot
wss <- (nrow(m_scale) - 1) * sum(apply(m_scale, 2, var))

for (i in 2:20) {
  wss[i] <- sum(kmeans(m_scale, centers = i)$withinss)
}

plot(1:20, wss, type = "b",
     xlab = "Number of Clusters",
     ylab = "Within groups sum of squares")


```

```{r}
k_means_results <- kmeans(m_scale, 2, 30)
k_means_results$cluster
k_means_results$size

```

```{r}
# -----------------------------------------------------------
# [缺失的步骤] 计算每个聚类中的单词总频次
# -----------------------------------------------------------

# 1. 将文档-词矩阵 (m) 转换为数据框
# m 是您之前代码中定义的: m <- as.matrix(dtm_cleaned)
df_words <- as.data.frame(m)

# 2. 将聚类结果添加进去
# k_means_results 是您之前代码中定义的
df_words$cluster <- k_means_results$cluster

# 3. 使用 aggregate 函数按聚类分组求和
# 这步会生成 word_totals_by_cluster 变量
word_totals_by_cluster <- aggregate(. ~ cluster, data = df_words, FUN = sum)

# 4. 检查一下是否生成成功
print("word_totals_by_cluster 生成成功！")
print(dim(word_totals_by_cluster)) # 应该显示 2 行 (因为有2个聚类) 和很多列
```


```{r}
# -----------------------------------------------------------
# [改进版] 绘制相对频率图 (Normalized by Cluster Size)
# -----------------------------------------------------------

# 1. 准备数据：计算相对频率
# 取出纯数值部分 (去掉第一列 cluster 标签)
counts_matrix <- as.matrix(word_totals_by_cluster[, -1])

# 计算每个 Cluster 的“总词数” (行求和)
cluster_totals <- rowSums(counts_matrix)

# 使用 sweep 函数进行除法运算：Counts / Total -> Frequency
# 1 表示按行操作 (Row-wise)
freq_matrix <- sweep(counts_matrix, 1, cluster_totals, "/")

# 2. 找出最常出现的词 (依然按总频次找 Top 25，这样最有代表性)
total_raw_counts <- colSums(counts_matrix)
top_n <- 25
# 降序排列获取索引
top_words_index <- order(total_raw_counts, decreasing = TRUE)[1:top_n]

# 3. 截取 Top 25 的“相对频率”数据
subset_freq_data <- freq_matrix[, top_words_index]

# 4. 绘图
par(mar = c(7, 5, 4, 2)) # 稍微增加左边距(5)给Y轴数值留空间
par(las = 2) # 文字垂直排列

barplot(
  subset_freq_data,
  beside = TRUE,
  col = c("blue", "green"), 
  main = "Top 25 Words by Relative Frequency", # 标题改了
  ylab = "Proportion (Relative Freq)",         # Y轴改成了比例
  border = NA
)

# 添加图例
legend("topright", 
       legend = c("Cluster 1", "Cluster 2"), 
       fill = c("blue", "green"))

```

```{r}
# -----------------------------------------------------------
# Visualizing Cluster Differences (聚类差异可视化)
# -----------------------------------------------------------

# 1. 准备数据：将情感得分和聚类结果合并到一个数据框中
# 注意：确保 sentiment_scores 和 k_means_results$cluster 长度一致
cluster_data <- data.frame(
  Sentiment = sentiment_scores,
  Cluster = as.factor(k_means_results$cluster)
)

# 2. 绘制箱线图 (Boxplot) 对比情感得分
# 箱线图中间的黑线代表中位数，箱体代表 50% 的数据分布范围
boxplot(Sentiment ~ Cluster, 
        data = cluster_data,
        col = c("lightblue", "lightgreen"),
        main = "Comparison of Sentiment Scores by Cluster",
        xlab = "Cluster Group",
        ylab = "Sentiment Score")

# 添加一条水平线表示 0 分（中性）
abline(h = 0, col = "red", lty = 2)
```

```{r}
# 3. (可选) 对比文章长度（词数）
# 计算每篇文章的总词数
doc_lengths <- rowSums(m) 

boxplot(doc_lengths ~ k_means_results$cluster,
        col = c("orange", "yellow"),
        main = "Comparison of Article Lengths by Cluster",
        xlab = "Cluster Group",
        ylab = "Total Word Count")
```



下面的都不要跑
```{r}

### Step 1: Setup and Define ChatGPT Function

library(httr)
library(jsonlite)

# 1. 设置 OpenAI API Key
# ⚠️ 请务必将下面的字符串替换为您自己的真实 API Key (以 sk- 开头)
api_key <- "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"

# 2. 定义调用 ChatGPT 的通用函数
# 这个函数接收一段文本和一个标题，返回一句话摘要
ask_chatgpt <- function(prompt_text, model = "gpt-3.5-turbo") {
  
  # 构造请求体
  body_data <- list(
    model = model,
    messages = list(
      list(role = "user", content = prompt_text)
    ),
    temperature = 0.5,
    max_tokens = 100 # 限制返回长度，避免废话
  )
  
  # 发送 POST 请求
response <- POST(
    # 确保引号内没有空格，颜色通常会变
    url = "https://api.openai.com/v1/chat/completions", 
    add_headers(Authorization = paste("Bearer", api_key)),
    content_type_json(),
    body = toJSON(body_data, auto_unbox = TRUE),
    encode = "json"
)
  
# ---------------------------------------------------------
  # [重点修正] 
  # 1. 使用 httr::content 明确指定函数
  # 2. 将结果赋值给 'api_result' 而不是 'content'，避免变量名冲突
  # ---------------------------------------------------------
  api_result <- httr::content(response, as = "parsed")
  
 if (!is.null(api_result$error)) {
    warning(paste("API Error:", api_result$error$message))
    return(NA)
  }
  
  # 提取回复内容
  return(api_result$choices[[1]]$message$content)
}

```

```{r}
### Step 2: Loop and Summarize Entries

# -----------------------------------------------------------
# 循环处理条目并生成摘要
# -----------------------------------------------------------

# 设定要处理的范围：这里取前 5 个用于测试
# 如果您想处理所有 100 个条目，可以将下一行改为 indices <- 1:length(wiki_titles)
indices <- 1:length(wiki_titles)

# 创建一个向量来存储摘要结果
summary_results <- character(length(indices))
# 使用您的 titles 变量作为名字
names(summary_results) <- wiki_titles[indices] 

cat("Starting summarization loop...\n")

for (i in seq_along(indices)) {
  idx <- indices[i]
  
  # 直接使用您代码中已有的 wiki_titles 和 texts 变量
  current_title <- wiki_titles[idx]
  
  # 获取对应的正文 (texts 变量)，并截取前 1000 个字符
  # 您的 texts 变量在之前的代码块中已经生成
  raw_text <- substr(texts[idx], 1, 1000)
  
  # 构造 Prompt
  my_prompt <- paste0(
    "Please summarize the Wikipedia entry for '", current_title, 
    "' in exactly one concise sentence based on the following text:\n\n", 
    raw_text
  )
  
  cat(paste0("[", i, "/", length(indices), "] Summarizing: ", current_title, "... "))
  
  # 调用函数
  result <- ask_chatgpt(my_prompt)
  
  # 存储结果
  summary_results[i] <- result
  
  cat("Done.\n")
  
  # 暂停 1 秒，避免速率限制
  Sys.sleep(1) 
}

# 打印生成的摘要
print(data.frame(Animal = names(summary_results), Summary = summary_results))
```

```{r}
library(httr)
library(jsonlite)

# -----------------------------------------------------------
# 诊断模式：检查为什么返回 NA (修正版)
# -----------------------------------------------------------

# 1. 请再次确认 Key 是否填入
debug_api_key <- "YOUR_API_KEY_HERE"  # <--- 请务必替换为您的 Key !!!

# 2. 发送一个极简的测试请求
cat("正在发送测试请求...\n")

response <- POST(
  url = "https://api.openai.com/v1/chat/completions",
  add_headers(Authorization = paste("Bearer", debug_api_key)),
  content_type_json(),
  body = toJSON(list(
    model = "gpt-3.5-turbo",
    messages = list(list(role = "user", content = "Hello")),
    max_tokens = 5
  ), auto_unbox = TRUE),
  encode = "json"
)

# 3. 打印服务器返回的状态码
status <- http_status(response)
cat("HTTP Status:", status$message, "\n")

# 4. 打印完整的返回内容
# [FIX] 这里强制使用 httr::content 避免报错
response_content <- httr::content(response, as = "text", encoding = "UTF-8")

cat("---------------------------------------------------\n")
cat("API 返回的详细信息:\n")
cat(response_content)
cat("\n---------------------------------------------------\n")
```

