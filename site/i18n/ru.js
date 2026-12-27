"use strict";

window.MACINFER_I18N = window.MACINFER_I18N || {};
window.MACINFER_I18N["ru"] = {
  metaDescription:
    "Запускайте передовые модели mixture-of-experts на вашем Mac. Горячие эксперты остаются в ОЗУ, остальные подгружаются с NVMe SSD, а API Anthropic и OpenAI работают локально.",
  strings: {
    "nav.homeLabel": "Главная MacInfer",
    "nav.primaryLabel": "Основная навигация",
    "nav.mobileLabel": "Мобильная навигация",
    "nav.langLabel": "Язык",
    "nav.quickstart": "Быстрый старт",
    "nav.apis": "API",
    "nav.calculator": "Калькулятор",
    "nav.benchmarks": "Бенчмарки",
    "nav.models": "Модели",
    "nav.docs": "Документация",
    "nav.github": "GitHub",
    "nav.menu": "Меню",
    "nav.close": "Закрыть",
    "ui.copy": "Копировать",
    "ui.copied": "Скопировано",
    "hero.title": "Запускайте передовые MoE-модели на своём Mac",
    "hero.lead":
      "Держите горячих экспертов в объединённой памяти, подгружайте остальных с NVMe SSD и запускайте официальные чекпоинты без изменений. Без облачного API, без переквантизации и с кэшем экспертов, который возвращает ОЗУ другим приложениям.",
    "hero.ctaStart": "Начать",
    "hero.ctaSize": "Рассчитать для Mac",
    "hero.proof1Val": "284B на 24 ГБ ОЗУ",
    "hero.proof1Desc": "DeepSeek-V4-Flash (156 ГБ): 7,7 ток/с точно, 10,0 ток/с с маршрутизацией по кэшу",
    "hero.proof2Val": "Без переквантизации",
    "hero.proof2Desc": "Официальные 4-битные и 8-битные веса сверяются побайтово",
    "hero.proof3Val": "API Anthropic и OpenAI",
    "hero.tabChat": "Чат в терминале",
    "hero.tabServe": "Локальный API-сервер",
    "hero.tabRepack": "Подготовка модели",
    "qs.title": "Быстрый старт",
    "server.title": "Локальные API для кодинг-агентов и приложений",
    "server.colApi": "API",
    "server.colRoute": "Маршрут",
    "server.colUsedBy": "Используется в",
    "server.usedOpenai": "fx, приложениях на OpenAI SDK",
    "server.codeTitle": "Запустите Qwen4-35B-A3B и отправьте запрос",
    "why.title": "Почему MacInfer",
    "why.lead": "MacInfer запускает крупные открытые модели на вашем Mac. Вы не платите за токены, а запросы никогда не покидают компьютер.",
    "why.colCap": "Возможность",
    "why.colEngine": "MacInfer",
    "why.r1Title": "MoE-модели больше объёма ОЗУ",
    "why.r1Desc": "Стримит холодных экспертов с NVMe SSD с упреждающей предзагрузкой. DeepSeek-V4-Flash (156 ГБ) генерирует 7,7 ток/с на 24 ГБ.",
    "why.r2Title": "Официальные веса чекпоинтов",
    "why.r2Desc": "Запускает MXFP4, NVFP4, MXFP8, FP8 и BF16 без изменений. Переупаковка никогда не меняет значения.",
    "why.r3Title": "Данные остаются на вашем Mac",
    "why.r3Desc": "Без аккаунтов и телеметрии. Локальный сервер принимает подключения только с этого Mac, сеть нужна лишь для скачивания моделей.",
    "why.r4Title": "Отзывчивый Mac при нехватке памяти",
    "why.r4Desc": "Монитор памяти возвращает macOS блоки кэша от 512 МиБ до 1,4 ГБ",
    "why.r5Title": "Интеграция с агентными сценариями",
    "why.r5Desc": "Локальные API Anthropic и OpenAI с повторным использованием промптов в ОЗУ + SSD",
    "calc.title": "Калькулятор подбора для Mac",
    "calc.lead": "Выберите чип, объём объединённой памяти и модель, чтобы оценить автокэш экспертов и рекомендуемую команду",
    "calc.chip": "Чип",
    "calc.ram": "Объединённая память",
    "calc.model": "Модель",
    "calc.legendFixed": "Фиксированные + состояние:",
    "calc.legendCache": "Кэш экспертов:",
    "calc.legendOs": "macOS + запас:",
    "calc.kvExperts": "Экспертов в ОЗУ",
    "calc.kvBw": "Пропускная способность ОЗУ",
    "calc.kvDisk": "Переупаковка на SSD",
    "calc.kvCommands": "Команды",
    "calc.verdictLow": "Фиксированные веса ({fixed} ГБ) оставляют мало ОЗУ для экспертов на {ram} ГБ",
    "calc.verdictFull": "Все эксперты помещаются в {ram} ГБ объединённой памяти. Ноль чтений с SSD после прогрева.",
    "calc.verdictGptOss16": "Укажите --cache-gb 4 на Mac с 16 ГБ, чтобы оставить память для macOS и приложений при стриминге с SSD",
    "calc.verdictStream": "Около {pct}% экспертов остаются горячими в ОЗУ, остальные подгружаются с SSD",
    "bench.title": "Бенчмарки",
    "bench.tabModels": "Модели",
    "bench.tabStreaming": "Стриминг и контроль памяти",
    "models.title": "Поддерживаемые модели",
    "models.lead": "Семь семейств открытых MoE-моделей на официальных чекпоинтах для генерации текста",
    "models.colModel": "Модель",
    "models.colParams": "Параметры",
    "models.colFormats": "Форматы",
    "models.colRepack": "Переупаковка",
    "models.colDecode": "Декодирование (M5 Pro 24 ГБ)",
    "models.colPrefill": "Предзаполнение",
    "models.gptDecode": "65 – 67 ток/с",
    "models.gptDecodeSub": "в ОЗУ",
    "models.gptPrefill": "2 179 – 2 804 ток/с",
    "models.gptPrefillSub": "промпты 1K – 8K",
    "models.inkDecode": "24,8 – 25,0 ток/с",
    "models.inkDecodeSub": "кэш 6 ГБ",
    "models.inkPrefillSub": "2,1 с / 1K токенов",
    "models.qwenDecode": "30,5 – 32,0 ток/с",
    "models.qwenDecodeSub": "кэш 10 ГБ · 25,2 на 6 ГБ с бонусом",
    "models.qwenPrefillSub": "4,6 с / 2,4K токенов",
    "models.dsDecodeSub": "10,0 с бонусом кэша",
    "models.dsPrefillSub": "10,4 с / 2K токенов",
    "models.gemmaDecode": "9,2 – 13,4 ток/с",
    "models.gemmaDecodeSub": "контекст 2,3K / код",
    "models.gemmaPrefill": "28 – 31 ток/с",
    "models.gemmaPrefillSub": "3,3 – 5,9 с / ход",
    "models.m5DecodeSub": "кэш 8,3 ГБ · 20,5 с бонусом кэша",
    "models.m5PrefillSub": "7,3 с / 1K токенов",
    "footer.license": "MacInfer · Лицензия Apache 2.0",
    "footer.github": "GitHub",
    "footer.readme": "README",
    "footer.design": "Архитектура",
    "footer.contributing": "Участие",
    "footer.security": "Безопасность",
    "footer.notices": "Уведомления"
  },
  html: {
    "hero.proof3DescHtml": "Локальный бэкенд <code>127.0.0.1:8740</code> для кодинг-агентов и SDK",
    "qs.footnoteHtml":
      'Или запустите <code>macinfer pull</code>, <code>macinfer chat</code> или <code>macinfer serve</code> без аргументов, чтобы выбрать модель интерактивно. Хотите собрать из исходников? Следуйте инструкциям CMake в <a class="text-link" href="https://github.com/macinfer/macinfer/blob/main/README.ru.md" data-repo-path="blob/main/README.ru.md" data-readme-link="true" target="_blank" rel="noopener">README</a>.',
    "server.leadHtml":
      "<code>macinfer serve</code> запускает сервер на <code>127.0.0.1:8740</code>, доступный только с этого Mac. Поддерживаются три API:",
    "bench.leadHtml":
      "Release-сборки на Apple M5 Pro с 24 ГБ ОЗУ (307 ГБ/с по спецификации, 287,8 ГБ/с по замерам), macOS 27.2.1 и Xcode 27.3. Тёмные полосы показывают текущий MacInfer, серые показывают старую сборку. Воспроизводимые скрипты лежат в <code>bench/</code>."
  },
  quickstart: {
    step1: {
      title: "1. Установите MacInfer",
      desc: "Установите macinfer и macinfer-repack через Homebrew"
    },
    models: {
      inkling: [
        {
          title: "2. Скачайте Inkling-2-Mini (20 ГБ)",
          desc: "pull скачивает официальный чекпоинт с Hugging Face, сверяет все контрольные суммы и переупаковывает экспертов в ~/.macinfer/models"
        },
        {
          title: "3. Начните чат",
          desc: "Сохраняет состояние диалога между репликами в терминале"
        }
      ],
      mistral5: [
        {
          title: "2. Скачайте Mistral 5 Nano (63,3 ГБ)",
          desc: "pull скачивает официальный чекпоинт MXFP4 и BF16 с Hugging Face, отбрасывает визуальные веса и MTP и переупаковывает 57,9 ГБ текстовых весов."
        },
        {
          title: "3. Начните чат",
          desc: "Использует токенизацию Tekken v15, автоподбор кэша и динамический контроль памяти. Добавьте --effort off для ответов без рассуждений."
        }
      ],
      gemma4: [
        {
          title: "2. Скачайте Gemma 4 26B-A4B (51,6 ГБ)",
          desc: "pull скачивает официальный BF16-чекпоинт с Hugging Face, проверяет каждый файл, отбрасывает визуальный модуль и переупаковывает 50,5 ГБ текстовых весов."
        },
        {
          title: "3. Начните чат",
          desc: "Использует split-KV внимание, автоподбор кэша и динамический контроль памяти. Добавьте --effort high для режима рассуждений."
        }
      ],
      gptoss: [
        {
          title: "2. Скачайте gpt-oss-20b (14 ГБ)",
          desc: "pull загружает только файлы MXFP4 и BF16, нужные MacInfer (13,8 из 41,3 ГБ), сверяет контрольные суммы и переупаковывает их"
        },
        {
          title: "3. Сгенерируйте текст",
          desc: "По умолчанию работает на GPU. Добавьте --cache-gb 4 на Mac с 16 ГБ или --cpu для расчётов на CPU."
        }
      ],
      qwen: [
        {
          title: "2. Скачайте Qwen4-35B-A3B-FP8 (60 ГБ)",
          desc: "pull загружает официальный FP8-релиз с Hugging Face, проверяет все контрольные суммы и переупаковывает его. Переупаковка занимает 58,5 ГБ на SSD. MacInfer отклоняет BF16-релиз, так как не квантизует веса."
        },
        {
          title: "3. Начните чат",
          desc: "Использует автоподбор кэша и контроль памяти. Передайте --cache-bonus 0.32 для снижения чтений с SSD при малом кэше или --effort off для ответов без рассуждений."
        }
      ],
      deepseek: [
        {
          title: "2. Скачайте DeepSeek-V4-Flash-0731 (167 ГБ)",
          desc: "pull сначала проверяет, хватает ли места на SSD для загрузки и переупаковки 156 ГБ. Если загрузка прервалась, просто запустите команду снова."
        },
        {
          title: "3. Начните чат",
          desc: "Использует автоподбор кэша, контроль памяти и --cache-bonus 0.32 (укажите 0 для точной маршрутизации)"
        }
      ]
    }
  },
  benchmarks: {
    models: {
      groups: [
        {
          title: "Скорость декодирования",
          sub: "Токенов в секунду во время генерации ответа",
          bars: [
            "gpt-oss-20b (все эксперты в ОЗУ)",
            "Inkling-2-Mini (фиксированный кэш 6 ГБ)",
            "Inkling-2-Mini (кэш 8 ГБ, контекст 31,2K)",
            "Qwen4-35B-A3B (кэш 10 ГБ)",
            "Qwen4-35B-A3B (кэш 6 ГБ, бонус кэша 0,32, промпт 2,4K)",
            "Qwen4-35B-A3B (кэш 6 ГБ, точный роутер, промпт 2,4K)",
            "Mistral 5 Nano (кэш 8,3 ГБ, точный роутер)",
            "Gemma 4 26B-A4B (автокэш, прогретый ход программирования)",
            "DeepSeek-V4-Flash (кэш 8 ГБ, бонус кэша 0,32)",
            "Gemma 4 26B-A4B (автокэш, контекст 2,3K, split-KV)",
            "DeepSeek-V4-Flash (кэш 8 ГБ, точный роутер)"
          ]
        },
        {
          title: "Скорость обработки промпта (prefill)",
          sub: "Токенов в секунду при чтении всего промпта моделью",
          bars: [
            "gpt-oss-20b (все эксперты в ОЗУ, промпт 1 024 токена)",
            "gpt-oss-20b (все эксперты в ОЗУ, промпт 2 048 токенов)",
            "gpt-oss-20b (все эксперты в ОЗУ, промпт 8 192 токена)",
            "Inkling-2-Mini (кэш 8 ГБ, промпт 1 024 токена)",
            "Qwen4-35B-A3B (кэш 6 ГБ, промпт 2 423 токена)",
            "DeepSeek-V4-Flash (кэш 8 ГБ, промпт 2 048 токенов)",
            "Mistral 5 Nano (кэш 8,3 ГБ, промпт 1 016 токенов)"
          ]
        }
      ],
      footnote: "gpt-oss-20b полностью помещается в ОЗУ. Остальные модели подгружают экспертов с SSD в кэш."
    },
    streaming: {
      groups: [
        {
          title: "Скорость декодирования DeepSeek-V4-Flash по сборкам",
          sub: "Токенов в секунду на официальной переупаковке 156 ГБ при стриминге с SSD на 24 ГБ ОЗУ",
          bars: [
            "Маршрутизация с учётом кэша (бонус 0,32, кодинг-промпт)",
            "Точный роутер (предзагрузка, единый пул, опережающее кодирование)",
            "Параллельные ядра (до предзагрузки)",
            "Первая сборка со стримингом GPU (кэш 8 ГБ)"
          ]
        },
        {
          title: "Скорость декодирования Inkling-2-Mini при открытых обычных приложениях",
          sub: "Медиана токенов в секунду за 3 прогона при нагрузке на ОЗУ от других приложений",
          bars: [
            "Inkling-2-Mini (контроль памяти включён)",
            "Inkling-2-Mini (контроль памяти выключен)"
          ]
        },
        {
          title: "Качество маршрутизации DeepSeek-V4-Flash",
          sub: "Правильных ответов из 100 вопросов набора оценки качества",
          bars: [
            "DeepSeek-V4-Flash (бонус кэша 0,32)",
            "DeepSeek-V4-Flash (точный роутер, BF16 KV-кэш)"
          ]
        }
      ],
      footnote: "Опциональный предиктор на 84 МБ для DeepSeek-V4 сокращает чтения с SSD на 17 – 20% и ускоряет декодирование на 6,8 – 6,9%."
    }
  }
};
