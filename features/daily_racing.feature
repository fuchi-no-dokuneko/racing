Feature: Daily racing pipeline acceptance
  The maintained pipeline must collect, parse, transform, model, and report a controlled race.

  Scenario: Collect and process a controlled race without mocked product boundaries
    Given a controlled racing source is running on IPv4 localhost
    When I collect its race with real headless Chrome
    Then every owned browser process is closed
    And captured horse records and diagnostics are stored
    When I transform the collected race into a model dataset
    And I train and reload the maintained racing model
    Then deterministic predictions and a screenshot are recorded
